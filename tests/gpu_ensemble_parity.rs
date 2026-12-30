//! Toy ensembles whose fits run on another backend (`--backend gpu|metal|cuda|reference`) give what the CPU gives.
//!
//! A build without the `gpu` feature refuses these backends at every entry point. A build with it is tested with the
//! `reference` backend, which runs everywhere, and with the GPU of the machine if it has one: the likelihoods agree,
//! the test statistics of the same toys agree to 2e-6, and every tail count, p-value and limit is the same. The last
//! part hands wrong end points to the certification, which has to find every one of them.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::api::{self, Backend, BinnedModel, GofConfig, HybridConfig};
use hep_combine::backend::EnsembleMonitor;
use hep_combine::combine_cli::saturated_gof_with_backend;
use hep_combine::gof_extra::{run_gof_extra, GofAlgorithm, GofExtraOptions};
use hep_combine::toys::{
    eval_hypo_test, feldman_cousins_1d, hybrid_new_limit, hybrid_new_significance,
    FeldmanCousinsOptions, HybridNewOptions,
};
use hep_combine::{datacard, quiet, Model};

/// A counting experiment with a kink in every kind of effect: asymmetric lnN, a bifurcated Gaussian constraint, a
/// Poisson constraint, and free normalisations with and without a constraint.
const KINKS: &str = "\
imax 4
jmax 2
kmax *
---
bin         a     b     c     d
observation 26    55    0     9
---
bin         a     a     a     b     b     c     c     d     d
process     sig   bkg   fake  sig   bkg   sig   bkg   sig   bkg
process     0     1     2     0     1     0     1     0     1
rate        6     15    3     2     50    0.8   0.7   4     7
---
lumi        lnN   1.05  1.05  -     1.05  1.05  1.05  1.05  1.05  1.05
scale       lnN   0.93/1.08   0.88/1.20   -   -   0.94/1.08   0.95/1.2   1.2   -   0.92/1.05
one_sided   lnN   -     1.04/1.01   -   -     1.02  -     -     0.99/1.04   -
fakes       gmN 6 -     -     0.5   -     -     -     -     -     -
norm        rateParam a bkg 1.0 [0.2,3.0]
norm        param 1.0 -0.15/+0.35 [0.2,3.0]
free        rateParam d bkg 1.0 [0.1,4.0]
free        rateParam b bkg 1.0 [0.1,4.0]
";

fn model_of(card: &str) -> Model {
    let card = datacard::parse("card.txt", card).expect("valid card");
    Model::new(&card, None).expect("valid model")
}

fn example_card(name: &str) -> PathBuf {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    examples.join(name).join("card.txt")
}

struct TempRunDir(PathBuf);

impl TempRunDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("hep-combine-backend-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempRunDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The exit code of the command line, and what it wrote to stdout and stderr.
fn run_cli(args: &[&str]) -> (i32, String, String) {
    let directory = TempRunDir::new();
    let out = Command::new(env!("CARGO_BIN_EXE_hep-combine"))
        .current_dir(&directory.0)
        .args(args)
        .output()
        .expect("hep-combine runs");
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    (
        out.status.code().unwrap_or(-1),
        text(&out.stdout),
        text(&out.stderr),
    )
}

/// The refusal of `backend` at every entry point of the library: a name and the error.
fn refusals(model: &Model, backend: Backend) -> Vec<(&'static str, String)> {
    let monitor = EnsembleMonitor::default();
    let hybrid = HybridNewOptions::default()
        .with_toys_per_point(4)
        .with_backend(backend);
    let belt = FeldmanCousinsOptions {
        toys_per_point: 4,
        points: 2,
        ..FeldmanCousinsOptions::default()
    };
    let belt = belt.with_backend(backend);
    let gof = GofExtraOptions {
        n_toys: 4,
        ..GofExtraOptions::default()
    };
    let gof = gof.with_backend(backend);
    let ks = GofAlgorithm::KolmogorovSmirnov;
    let entry_points = [
        ("test", eval_hypo_test(model, 1.0, &hybrid).err()),
        ("limit", hybrid_new_limit(model, &hybrid, &quiet).err()),
        (
            "significance",
            hybrid_new_significance(model, &hybrid).err(),
        ),
        ("belt", feldman_cousins_1d(model, &belt, &quiet).err()),
        ("KS", run_gof_extra(model, ks, &gof, &quiet).err()),
        (
            "saturated",
            saturated_gof_with_backend(model, 4, 1, 125.0, backend, &monitor).err(),
        ),
    ];
    let refusal = |(name, error): (&'static str, Option<String>)| {
        (
            name,
            error.unwrap_or_else(|| panic!("{name} with {backend} was not refused")),
        )
    };
    entry_points.into_iter().map(refusal).collect()
}

#[cfg(not(feature = "gpu"))]
#[test]
fn a_build_without_the_feature_refuses_every_other_backend() {
    let model = model_of(KINKS);
    for backend in [
        Backend::Gpu,
        Backend::Metal,
        Backend::Cuda,
        Backend::Reference,
    ] {
        for (name, error) in refusals(&model, backend) {
            assert!(error.contains("--features gpu"), "{name}: {error}");
        }
    }

    let card = example_card("quick_demo");
    let binned = BinnedModel::from_file(&card, "125").unwrap();
    let limits = HybridConfig::default().with_backend(Backend::Gpu);
    let error = api::hybrid_limits(&binned, &limits)
        .unwrap_err()
        .to_string();
    assert!(error.contains("--features gpu"), "{error}");
    let gof = GofConfig::default().with_backend(Backend::Gpu);
    let error = api::goodness_of_fit(&binned, &gof).unwrap_err().to_string();
    assert!(error.contains("--features gpu"), "{error}");

    let card = card.to_str().unwrap();
    for command in [
        vec!["hybrid-limits", card, "--backend", "gpu"],
        vec!["feldman-cousins", card, "--backend", "metal"],
        vec!["gof", card, "--backend", "reference"],
        vec!["combine", "-M", "HybridNew", card, "--backend", "gpu"],
        vec!["combine", "-M", "FeldmanCousins", card, "--backend", "cuda"],
        "combine -M GoodnessOfFit CARD --algo saturated --backend gpu"
            .split(' ')
            .map(|word| if word == "CARD" { card } else { word })
            .collect(),
    ] {
        let (code, _, stderr) = run_cli(&command);
        assert_ne!(code, 0, "{command:?} was not refused");
        assert!(stderr.contains("--features gpu"), "{command:?}: {stderr}");
    }
}

#[test]
fn the_command_line_refuses_what_is_no_backend() {
    let card = example_card("quick_demo");
    let card = card.to_str().unwrap();
    for command in [
        vec!["hybrid-limits", card, "--backend", "auto"],
        vec!["combine", "-M", "HybridNew", card, "--backend", "auto"],
    ] {
        let (code, _, stderr) = run_cli(&command);
        assert_ne!(code, 0);
        let expected = "unknown backend 'auto': expected one of cpu, gpu, metal, cuda, reference";
        assert!(stderr.contains(expected), "{command:?}: {stderr}");
    }
    // `--backend` is scoped strictly to toy-ensemble methods even when `cpu` is passed explicitly.
    let (code, _, stderr) = run_cli(&[
        "combine",
        "-M",
        "AsymptoticLimits",
        card,
        "--backend",
        "cpu",
    ]);
    assert_ne!(code, 0);
    assert!(stderr.contains("AsymptoticLimits"), "{stderr}");
}

/// The CPU is the default, and says nothing about backends: its output is what it always was.
#[test]
fn the_output_of_the_cpu_does_not_mention_backends() {
    for config in [
        serde_json::to_string(&GofConfig::default()).unwrap(),
        serde_json::to_string(&HybridConfig::default()).unwrap(),
    ] {
        assert!(!config.contains("backend"), "{config}");
    }
    let model = BinnedModel::from_file(example_card("quick_demo"), "125").unwrap();
    let gof = GofConfig::default().with_toys(3);
    let summary = api::goodness_of_fit(&model, &gof).unwrap();
    assert_eq!(summary.ensemble, None);
    assert!(!serde_json::to_string(&summary)
        .unwrap()
        .contains("ensemble"));
    let explicit = gof.with_backend(Backend::Cpu);
    assert_eq!(api::goodness_of_fit(&model, &explicit).unwrap(), summary);
}

#[cfg(feature = "gpu")]
mod with_devices {
    use std::ops::Range;

    use hep_combine::api::{ApiGofAlgorithm, EnsembleStats};
    use hep_combine::ensemble::certify::{certify, Certificate, Minimum};
    use hep_combine::ensemble::setup::FitSetup;
    use hep_combine::ensemble::{deviance_and_gradient, Engine};
    use hep_combine::fit::{fit, Metric, Rng};
    use hep_combine::model::{
        CellStat, DataOverlay, McStatModel, TemplateMode, YieldExpr, YieldScale,
    };
    use hep_combine::toys::{
        eval_hypo_test_crn, feldman_cousins_1d_crn, feldman_cousins_2d, generate_toys,
        hybrid_new_limit_crn, FcPointResult, HybridNewResult, HybridRule, HypoTestPoint,
        TailDirection, TestStatKind, ToyMode,
    };

    use super::*;

    /// How much two backends may differ in the likelihood ratio of a toy. Near a minimum it changes with the square of
    /// the distance to it.
    const PRECISION: f64 = 2e-6;
    /// The same for a distance between two distributions, which changes with the distance to the minimum itself. The
    /// CPU's fits stop earlier than what a certificate asks for, so the difference is mostly theirs.
    const DISTANCE_PRECISION: f64 = 5e-6;

    /// The backends of this machine: the reference, and its GPU if it has one.
    fn devices() -> Vec<Backend> {
        let gpu = if cfg!(target_os = "macos") {
            Backend::Metal
        } else {
            Backend::Cuda
        };
        let mut devices = vec![Backend::Reference];
        match Engine::new(&model_of(KINKS), gpu, &EnsembleMonitor::default()) {
            Ok(engine) => {
                println!("testing {gpu}: {}", engine.device().name);
                devices.push(gpu);
            }
            Err(error) => {
                assert!(error.contains("no usable GPU"), "{error}");
                println!("NOT testing {gpu}: {error}");
            }
        }
        devices
    }

    /// An example of the repository, with the ranges that Combine gives its parameters.
    fn example(name: &str) -> Model {
        let (card, model) =
            hep_combine::load(example_card(name).to_str().unwrap(), "125", &quiet).unwrap();
        model.with_combine_ranges(&card)
    }

    /// Bins with an MC-statistics parameter each, of which two are empty: there the parameter has a kink.
    fn with_empty_bins() -> Model {
        let mut model = model_of(
            "\
imax 5
jmax 1
kmax *
---
bin         a    b    c    d    e
observation 0    3    0    12   41
---
bin         a    a    b    b    c    c    d    d    e    e
process     sig  bkg  sig  bkg  sig  bkg  sig  bkg  sig  bkg
process     0    1    0    1    0    1    0    1    0    1
rate        0.9  0.6  1.5  2.1  0.4  1.2  3    9    2    38
---
lumi        lnN  1.03 1.03 1.03 1.03 1.03 1.03 1.03 1.03 1.03 1.03
bkg         lnN  -    1.2  -    1.2  -    1.2  -    1.2  -    1.2
",
        );
        model.bb = vec![true; 5];
        model.structure_mut().rel_err = vec![0.1, 0.4, 0.1, 0.3, 0.1, 0.35, 0.05, 0.2, 0.05, 0.1];
        model
    }

    /// The "quick_demo" with four free parameters: the CPU stops earlier in the fits of a small model.
    fn with_few_free_parameters() -> Model {
        let mut model = example("quick_demo");
        let poi = model.primary_poi();
        let others = (0..model.names.len()).filter(|&k| k != poi && !model.constant.contains(&k));
        let held: Vec<usize> = others.skip(3).collect();
        assert!(!held.is_empty());
        model.constant.extend(held);
        model
    }

    /// The cards of the comparisons of ensembles, with a factor for the number of toys: large models get fewer.
    fn models() -> [(&'static str, Model, usize); 4] {
        [
            ("quick_demo", example("quick_demo"), 4),
            ("scale_500bin", example("scale_500bin"), 1),
            ("kinks", model_of(KINKS), 4),
            ("empty bins", with_empty_bins(), 4),
        ]
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Models that the kernels do not support
    // ---------------------------------------------------------------------------------------------------------------

    #[test]
    fn a_model_with_an_unsupported_part_is_refused_by_name() {
        let with_line = |line: &str| model_of(&format!("{KINKS}{line}\n"));
        let mut scaled_by_an_expression = model_of(KINKS);
        let poi = scaled_by_an_expression.primary_poi();
        let structure = scaled_by_an_expression.structure_mut();
        structure.yield_exprs.push(YieldExpr {
            name: "r_squared".into(),
            expr: hep_combine::formula::parse("@0*@0").unwrap(),
            args: vec![poi],
        });
        structure.cell_yield_scale[0] = YieldScale::Expr(0);
        let mut single_process_statistics = model_of(KINKS);
        let parameter = (single_process_statistics)
            .add_parameter("prop_a_bkg", 0.0, (-7.0, 7.0))
            .unwrap();
        let cell_stats = &mut single_process_statistics.structure_mut().cell_stats;
        cell_stats.push(CellStat {
            param: parameter,
            cell: 1,
            poisson: None,
        });

        let unsupported = [
            (
                with_line("twice rateParam c bkg (2*@0) free"),
                "rateParams that are formulas (here: twice)",
            ),
            (
                with_line("penalty constr @0-1.0 free 0.5"),
                "constraints on formulas (here: penalty)",
            ),
            (
                with_line("g gmM - 0.2 - - - - - - -"),
                "constraints other than Gaussian and Poisson ones (here: g)",
            ),
            (
                scaled_by_an_expression,
                "yields scaled by expressions of a physics model (here: r_squared)",
            ),
            (
                single_process_statistics,
                "MC-statistics parameters of single processes (here: prop_a_bkg)",
            ),
            (
                with_empty_bins().with_mc_stat_model(McStatModel::GammaBbLite),
                "the multiplicative MC-statistics model (here: GammaBbLite)",
            ),
        ];
        for (model, reason) in unsupported {
            // also with a test statistic that needs no fits
            let lep = HybridNewOptions::default()
                .with_test_stat(TestStatKind::Lep)
                .with_backend(Backend::Reference);
            let lep = eval_hypo_test(&model, 1.0, &lep).unwrap_err();
            let mut errors = refusals(&model, Backend::Reference);
            errors.push(("LEP", lep));
            for (name, error) in errors {
                assert!(error.contains(reason), "{name}: {error}");
                assert!(error.contains("use --backend cpu"), "{name}: {error}");
            }
        }
    }

    /// The other system's GPU is an error, never a silent fall back to the CPU.
    #[test]
    fn a_missing_device_is_an_error() {
        let missing = if cfg!(target_os = "macos") {
            Backend::Cuda
        } else {
            Backend::Metal
        };
        for (name, error) in refusals(&model_of(KINKS), missing) {
            assert!(error.contains("no usable GPU"), "{name}: {error}");
        }
    }

    // ---------------------------------------------------------------------------------------------------------------
    // The likelihood
    // ---------------------------------------------------------------------------------------------------------------

    /// A point with the parameters of interest in `poi_range` and pulls of the size of what toys have.
    fn random_point(model: &Model, poi_range: &Range<f64>, rng: &mut Rng) -> Vec<f64> {
        let coordinate = |(k, &(lower, upper)): (usize, &(f64, f64))| {
            let x = if model.pois.contains(&k) {
                poi_range.start + (poi_range.end - poi_range.start) * rng.uniform()
            } else {
                model.initial[k] * rng.normal(1.0, 0.1) + rng.normal(0.0, 0.7)
            };
            x.clamp(lower, upper)
        };
        model.bounds.iter().enumerate().map(coordinate).collect()
    }

    /// The likelihood and its gradient at random points for toy data, on all devices.
    fn assert_same_likelihood(name: &str, model: &Model) {
        const TOYS: usize = 70;
        let toys = generate_toys(model, TOYS, 1.0, ToyMode::Frequentist, 7).unwrap();
        let toys: Vec<DataOverlay> = toys.into_iter().map(|toy| toy.into_overlay()).collect();
        let mut rng = Rng::new(11);
        let points: Vec<Vec<f64>> = (0..TOYS)
            .map(|_| random_point(model, &(0.0..3.0), &mut rng))
            .collect();
        for backend in devices() {
            let engine = Engine::new(model, backend, &EnsembleMonitor::default()).unwrap();
            let found = engine.device_likelihood(&toys, &points.concat()).unwrap();
            let gradients = found.gradient.chunks_exact(model.names.len());
            for (((toy, point), value), gradient) in
                (toys.iter().zip(&points).zip(&found.deviance)).zip(gradients)
            {
                let toy_model = model.with_data_overlay(toy.clone());
                let (expected, slopes) = deviance_and_gradient(&toy_model, point);
                // of the size of the largest term, as a slope is a sum over many bins
                let largest = slopes
                    .iter()
                    .fold(1.0, |largest, s| f64::max(largest, s.abs()));
                assert!(
                    (value - expected).abs() <= 1e-5 * (1.0 + expected.abs()),
                    "{name}, {backend}: likelihood {value} instead of {expected}"
                );
                for ((slope, expected), parameter) in gradient.iter().zip(&slopes).zip(&model.names)
                {
                    assert!(
                        (slope - expected).abs() <= 1e-5 * largest,
                        "{name}, {backend}: slope in {parameter} {slope} instead of {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn devices_compute_the_likelihood_of_the_cpu() {
        for (name, model, _) in models() {
            assert_same_likelihood(name, &model);
        }
    }

    #[test]
    fn devices_compute_every_kind_of_template() {
        for mode in [
            TemplateMode::Density,
            TemplateMode::Events,
            TemplateMode::Unnormalized,
        ] {
            for log in [false, true] {
                let mut model = example("quick_demo");
                for template in &mut model.structure_mut().templates {
                    template.mode = mode;
                    template.log = log;
                    for morph in template.morphs.iter_mut().filter(|_| log) {
                        // the coefficients are now those of logarithms
                        let largest = (morph.diff.iter().chain(&morph.sum))
                            .fold(1e-9, |largest, x| f64::max(largest, x.abs()));
                        morph.diff.iter_mut().for_each(|x| *x *= 0.4 / largest);
                        morph.sum.iter_mut().for_each(|x| *x *= 0.4 / largest);
                    }
                }
                assert_same_likelihood(&format!("{mode:?} log={log}"), &model);
            }
        }
    }

    #[test]
    fn devices_respect_masks_frozen_shifts_and_ignored_constraints() {
        let model = with_empty_bins();
        let masked = model.with_channel_mask(vec![false, true, false, false, true]);
        assert_same_likelihood("masked channels", &masked);
        let frozen = model.with_bb_frozen(vec![Some(0.0), None, Some(0.7), Some(-0.4), None]);
        assert_same_likelihood("frozen shifts", &frozen);
        let mut narrow = model.clone();
        narrow.bb_range = Some(0.3);
        assert_same_likelihood("shifts with a narrow range", &narrow);
        let mut unconstrained = model_of(KINKS);
        let index = |name| unconstrained.names.iter().position(|n| n == name).unwrap();
        unconstrained.ignored_constraints = vec![index("norm"), index("fakes"), index("scale")];
        assert_same_likelihood("ignored constraints", &unconstrained);
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Ensembles of toys, compared with those of the CPU
    // ---------------------------------------------------------------------------------------------------------------

    /// What an ensemble gives: test statistics, which are the same to a precision, and the numbers that follow from
    /// their tail counts, which are the same to the last bit.
    struct Outcome {
        statistics: Vec<f64>,
        conclusions: Vec<f64>,
    }

    /// Run the same ensemble on the CPU and on all devices, and compare within `PRECISION`.
    fn assert_same_ensemble(
        name: &str,
        run: impl Fn(Backend, &EnsembleMonitor) -> Result<Outcome, String>,
    ) {
        assert_same_ensemble_within(name, PRECISION, run);
    }

    /// Run the same ensemble on the CPU and on all devices, and compare within `precision`.
    fn assert_same_ensemble_within(
        name: &str,
        precision: f64,
        run: impl Fn(Backend, &EnsembleMonitor) -> Result<Outcome, String>,
    ) {
        let monitor = EnsembleMonitor::default();
        let cpu = run(Backend::Cpu, &monitor).unwrap();
        assert_eq!(monitor.stats(), EnsembleStats::default());
        for backend in devices() {
            let monitor = EnsembleMonitor::default();
            let device = run(backend, &monitor).unwrap();
            let stats = monitor.stats();
            assert_eq!(
                device.statistics.len(),
                cpu.statistics.len(),
                "{name}, {backend}"
            );
            let pairs = cpu.statistics.iter().zip(&device.statistics);
            // (two infinite statistics are the same)
            let difference = |(a, b): (&f64, &f64)| if a == b { 0.0 } else { (a - b).abs() };
            let largest = pairs.map(difference).fold(0.0, f64::max);
            println!("{name}, {backend}: largest difference {largest:.1e}; {stats}");
            assert!(largest <= precision, "{name}, {backend}: {largest:e}");
            let bits = |values: &[f64]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&device.conclusions),
                bits(&cpu.conclusions),
                "{name}, {backend}: {:?} instead of {:?}",
                device.conclusions,
                cpu.conclusions
            );
            assert!(
                stats.total_toys > 0,
                "{name}, {backend}: no toys were fitted"
            );
            assert!(
                stats.certified_fraction() >= 0.95,
                "{name}, {backend}: {stats}"
            );
        }
    }

    fn outcome_of_point(point: &HypoTestPoint, tail: TailDirection) -> Outcome {
        Outcome {
            statistics: point.q_sb.iter().chain(&point.q_b).copied().collect(),
            conclusions: vec![
                point.q_obs,
                point.k_b(tail) as f64,
                point.clsb,
                point.clsb_err,
                point.clb,
                point.clb_err,
                point.cls,
                point.cls_err,
            ],
        }
    }

    const FITTED_STATISTICS: [TestStatKind; 5] = [
        TestStatKind::Lhc,
        TestStatKind::LhcFc,
        TestStatKind::Profile,
        TestStatKind::Tev,
        TestStatKind::Mlz,
    ];

    #[test]
    fn hybrid_new_points_are_the_same() {
        for (name, model, factor) in models() {
            for kind in FITTED_STATISTICS {
                let options = HybridNewOptions::default()
                    .with_test_stat(kind)
                    .with_toys_per_point(120 * factor)
                    .with_full_b_toys(true);
                assert_same_ensemble(&format!("{name}, {}", kind.as_str()), |backend, monitor| {
                    let options = options.clone().with_backend(backend).with_monitor(monitor);
                    let point = eval_hypo_test(&model, 1.0, &options)?;
                    Ok(outcome_of_point(&point, kind.tail_direction()))
                });
            }
        }
    }

    #[test]
    fn hybrid_new_points_of_other_toys_are_the_same() {
        let model = example("quick_demo");
        for mode in [ToyMode::PriorPredictive, ToyMode::NoSystematics] {
            for is_fitted in [true, false] {
                let options = HybridNewOptions::default()
                    .with_toy_mode(mode)
                    .with_toys_per_point(400)
                    .with_fit_nuisances(is_fitted);
                let name = format!("{}, nuisances fitted: {is_fitted}", mode.as_str());
                assert_same_ensemble(&name, |backend, monitor| {
                    let options = options.clone().with_backend(backend).with_monitor(monitor);
                    let point = eval_hypo_test(&model, 0.5, &options)?;
                    Ok(outcome_of_point(&point, options.test_stat.tail_direction()))
                });
            }
        }
    }

    /// The statistic of LEP has no fits. It only needs the model to be one that the device supports.
    #[test]
    fn the_statistic_without_fits_is_bit_identical() {
        let model = example("quick_demo");
        let options = HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lep)
            .with_toys_per_point(200);
        let cpu = eval_hypo_test(&model, 1.0, &options).unwrap();
        for backend in devices() {
            let options = options.clone().with_backend(backend);
            assert_eq!(eval_hypo_test(&model, 1.0, &options).unwrap(), cpu);
        }
    }

    #[test]
    fn common_random_numbers_are_the_same() {
        let model = example("quick_demo");
        let options = HybridNewOptions::default()
            .with_toys_per_point(400)
            .with_crn(true);
        for r in [0.2, 0.8] {
            assert_same_ensemble(&format!("CRN at {r}"), |backend, monitor| {
                let options = options.clone().with_backend(backend).with_monitor(monitor);
                let point = eval_hypo_test_crn(&model, r, &options)?;
                Ok(outcome_of_point(&point, TailDirection::Right))
            });
        }
    }

    /// A limit with everything that led to it: the points where the search went, and their p-values.
    fn outcome_of_limit(limit: HybridNewResult) -> Outcome {
        let mut conclusions = vec![
            limit.observed,
            limit.observed_err,
            limit.iterations as f64,
            limit.total_toys as f64,
        ];
        for (quantile, expected, error) in limit.expected {
            conclusions.extend([quantile, expected, error]);
        }
        let mut statistics = Vec::new();
        for point in &limit.grid.points {
            let point_outcome = outcome_of_point(point, TailDirection::Right);
            statistics.extend(point_outcome.statistics);
            conclusions.push(point.r);
            conclusions.extend(point_outcome.conclusions);
        }
        Outcome {
            statistics,
            conclusions,
        }
    }

    #[test]
    fn whole_limits_are_the_same() {
        for (name, model) in [
            ("quick_demo", example("quick_demo")),
            ("kinks", model_of(KINKS)),
        ] {
            let options = HybridNewOptions::default()
                .with_toys_per_point(200)
                .with_r_max(5.0)
                .with_expected_quantiles(vec![0.16, 0.5, 0.84]);
            assert_same_ensemble(&format!("limit of {name}"), |backend, monitor| {
                let options = options.clone().with_backend(backend).with_monitor(monitor);
                hybrid_new_limit(&model, &options, &quiet).map(outcome_of_limit)
            });
            let pmu = options.clone().with_rule(HybridRule::Pmu);
            assert_same_ensemble(&format!("CRN limit of {name}"), |backend, monitor| {
                let options = pmu.clone().with_backend(backend).with_monitor(monitor);
                hybrid_new_limit_crn(&model, &options, &quiet).map(outcome_of_limit)
            });
        }
    }

    /// Without systematic uncertainties, the toys of a counting experiment have few different values: the expected
    /// limits compare equal numbers with each other.
    #[test]
    fn expected_limits_of_toys_with_equal_statistics_are_the_same() {
        let model = model_of(
            "\
imax 2
jmax 1
kmax 1
bin         a    b
observation 3    1
bin         a    a    b    b
process     sig  bkg  sig  bkg
process     0    1    0    1
rate        2.0  2.5  1.0  0.8
lumi lnN    1.05 1.1  1.05 1.1
",
        );
        let options = HybridNewOptions::default()
            .with_toy_mode(ToyMode::NoSystematics)
            .with_toys_per_point(400)
            .with_full_b_toys(true)
            .with_r_max(8.0)
            .with_expected_quantiles(vec![0.025, 0.16, 0.5, 0.84, 0.975]);
        // (many toys are exactly at the observed value, so fewer than usual are left to the device)
        let run = |backend: Backend| {
            let options = options.clone().with_backend(backend);
            outcome_of_limit(hybrid_new_limit(&model, &options, &quiet).unwrap())
        };
        let cpu = run(Backend::Cpu);
        for backend in devices() {
            assert_eq!(run(backend).conclusions, cpu.conclusions, "{backend}");
        }
    }

    #[test]
    fn significances_are_the_same() {
        for (name, model, factor) in models() {
            let options = HybridNewOptions::lhc_significance().with_toys_per_point(120 * factor);
            assert_same_ensemble(&format!("significance of {name}"), |backend, monitor| {
                let options = options.clone().with_backend(backend).with_monitor(monitor);
                let found = hybrid_new_significance(&model, &options)?;
                Ok(Outcome {
                    statistics: found.q0_toys,
                    conclusions: vec![
                        found.q0_obs,
                        found.k_tail as f64,
                        found.p_value,
                        found.significance,
                    ],
                })
            });
        }
    }

    fn outcome_of_belt(points: &[FcPointResult]) -> Outcome {
        let conclusions = |point: &FcPointResult| {
            let in_belt = f64::from(u8::from(point.in_belt));
            [point.q_obs, point.p_value, point.p_value_err, in_belt]
        };
        let statistics = |point: &FcPointResult| {
            let mut statistics = point.q_toys.clone();
            statistics.push(point.q_crit);
            statistics
        };
        Outcome {
            statistics: points.iter().flat_map(statistics).collect(),
            conclusions: points.iter().flat_map(conclusions).collect(),
        }
    }

    #[test]
    fn feldman_cousins_belts_are_the_same() {
        for (name, model, factor) in models() {
            let options = FeldmanCousinsOptions {
                toys_per_point: 30 * factor,
                points: 5,
                r_max: 2.0,
                ..FeldmanCousinsOptions::default()
            };
            for is_common in [false, true] {
                let name = format!("belt of {name}, common numbers: {is_common}");
                assert_same_ensemble(&name, |backend, monitor| {
                    let options = options.clone().with_backend(backend).with_monitor(monitor);
                    let belt = if is_common {
                        feldman_cousins_1d_crn(&model, &options, &quiet)?
                    } else {
                        feldman_cousins_1d(&model, &options, &quiet)?
                    };
                    let mut outcome = outcome_of_belt(&belt.scan);
                    outcome.conclusions.extend([belt.lower, belt.upper]);
                    outcome.conclusions.extend([belt.lower_err, belt.upper_err]);
                    Ok(outcome)
                });
            }
        }
    }

    #[test]
    fn feldman_cousins_belts_in_two_dimensions_are_the_same() {
        let mut model = model_of(KINKS);
        let r = model.primary_poi();
        let other = model.add_parameter("r2", 1.0, (0.0, 10.0)).unwrap();
        // the signal of the channels c and d
        for cell in [5, 7] {
            model.structure_mut().cell_yield_scale[cell] = YieldScale::Param(other);
        }
        model.redefine_pois(vec![r, other]).unwrap();
        let options = FeldmanCousinsOptions {
            toys_per_point: 150,
            ..FeldmanCousinsOptions::default()
        };
        assert_same_ensemble("belt in two dimensions", |backend, monitor| {
            let options = options.clone().with_backend(backend).with_monitor(monitor);
            let grid = [0.0, 0.7, 1.8];
            let points = feldman_cousins_2d(&model, ("r", &grid), ("r2", &grid), &options)?;
            Ok(outcome_of_belt(&points))
        });
    }

    #[test]
    fn saturated_goodness_of_fit_is_the_same() {
        for (name, model, factor) in models() {
            assert_same_ensemble(&format!("saturated test of {name}"), |backend, monitor| {
                let found =
                    saturated_gof_with_backend(&model, 120 * factor, 3, 125.0, backend, monitor)?;
                Ok(Outcome {
                    conclusions: vec![found.obs, found.p_value.unwrap(), found.n_dropped as f64],
                    statistics: found.toys,
                })
            });
        }
    }

    #[test]
    fn distance_tests_of_goodness_of_fit_are_the_same() {
        let small = ("a small model", with_few_free_parameters(), 4);
        for (name, model, factor) in models().into_iter().chain([small]) {
            for algorithm in [
                GofAlgorithm::KolmogorovSmirnov,
                GofAlgorithm::AndersonDarling,
            ] {
                for fixed_r in [None, Some(0.5)] {
                    let options = GofExtraOptions {
                        n_toys: 60 * factor,
                        fixed_r,
                        ..GofExtraOptions::default()
                    };
                    let name = format!("{} of {name}, r {fixed_r:?}", algorithm.as_str());
                    assert_same_ensemble_within(&name, DISTANCE_PRECISION, |backend, monitor| {
                        let options = options.clone().with_backend(backend).with_monitor(monitor);
                        let found = run_gof_extra(&model, algorithm, &options, &quiet)?;
                        // the statistic of a channel with one bin is always 0
                        let has_shape = found.observed.channels.iter().any(|c| c.n_bins > 1);
                        assert_eq!(found.toy_values.iter().any(|&x| x > 0.0), has_shape);
                        let channels = found.channel_p_values.iter();
                        let mut conclusions: Vec<f64> =
                            channels.map(|(_, p)| p.unwrap_or(-1.0)).collect();
                        conclusions.push(found.p_value.unwrap());
                        conclusions.push(found.n_dropped as f64);
                        Ok(Outcome {
                            statistics: found.toy_values,
                            conclusions,
                        })
                    });
                }
            }
        }
    }

    // ---------------------------------------------------------------------------------------------------------------
    // The interfaces
    // ---------------------------------------------------------------------------------------------------------------

    #[test]
    fn the_api_gives_the_same_and_says_what_the_device_did() {
        let model = BinnedModel::from_file(example_card("quick_demo"), "125").unwrap();
        for algorithm in [
            ApiGofAlgorithm::Saturated,
            ApiGofAlgorithm::Ks,
            ApiGofAlgorithm::Ad,
        ] {
            let config = GofConfig::default().with_algorithm(algorithm);
            let cpu = api::goodness_of_fit(&model, &config).unwrap();
            let config = config.with_backend(Backend::Reference);
            let device = api::goodness_of_fit(&model, &config).unwrap();
            assert_eq!(device.p_value, cpu.p_value);
            assert_eq!(device.ensemble.unwrap().total_toys, 100);
            let json = serde_json::to_string(&config).unwrap();
            assert!(json.contains("\"backend\":\"reference\""), "{json}");
            assert_eq!(serde_json::from_str::<GofConfig>(&json).unwrap(), config);
        }
        let config = HybridConfig::default().with_toys_per_point(100);
        let cpu = api::hybrid_limits(&model, &config).unwrap();
        let config = config.with_backend(Backend::Reference);
        let mut device = api::hybrid_limits(&model, &config).unwrap();
        let stats = device.ensemble.take().unwrap();
        assert_eq!(stats.total_toys, device.total_toys);
        assert_eq!(device, cpu);
    }

    /// The results of both command lines on stdout do not depend on the backend.
    #[test]
    fn the_command_lines_print_the_same() {
        let card = example_card("quick_demo");
        let card = card.to_str().unwrap();
        for command in [
            "hybrid-limits CARD --toys 100",
            "hybrid-limits CARD --toys 100 --significance",
            "feldman-cousins CARD --toys 60 --points 5 --r-max 2.5",
            "gof CARD --toys 60",
            "gof CARD --toys 60 --algo ks",
            "gof CARD --toys 60 --algo ad",
            "combine -M HybridNew CARD --LHCmode LHC-limits -T 100",
            "combine -M HybridNew CARD --LHCmode LHC-significance -T 100",
            "combine -M GoodnessOfFit CARD --algo saturated -t 40 --toysFrequentist",
            "combine -M GoodnessOfFit CARD --algo KS -t 40 --toysFrequentist",
        ] {
            let words = |backend: &'static str| -> Vec<&str> {
                let words = command.split(' ');
                let words = words.map(|word| if word == "CARD" { card } else { word });
                words.chain(["--backend", backend]).collect()
            };
            let (code, stdout, stderr) = run_cli(&words("cpu"));
            assert_eq!(code, 0, "{command}: {stderr}");
            assert!(!stderr.contains("backend"), "{command}: {stderr}");
            let (code, device_stdout, device_stderr) = run_cli(&words("reference"));
            assert_eq!(code, 0, "{command}: {device_stderr}");
            assert!(
                device_stderr.contains("backend reference: "),
                "{device_stderr}"
            );
            assert_eq!(device_stdout, stdout, "{command}");
        }
        let limits = [
            "combine",
            "-M",
            "AsymptoticLimits",
            card,
            "--backend",
            "reference",
        ];
        let (code, _, stderr) = run_cli(&limits);
        assert_ne!(code, 0);
        assert!(stderr.contains("runs on the CPU only"), "{stderr}");
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Faults: the certification finds every wrong end point
    // ---------------------------------------------------------------------------------------------------------------

    /// The best fit of a toy by the CPU, and what the certification needs to judge other points.
    struct CertifiedToy {
        toy: Model,
        nll: f64,
        point: Vec<f64>,
    }

    impl CertifiedToy {
        fn certify(&self, setup: &FitSetup, end: Vec<f64>) -> Option<Minimum> {
            let mut evaluations = 0;
            let likelihood = |point: &[f64]| self.toy.nll_and_grad(point);
            certify(setup, 32, likelihood, end, &mut evaluations).ok()
        }

        /// A wrong end point is either refused, or found to be wrong and led to the minimum.
        fn assert_detected(&self, setup: &FitSetup, end: Vec<f64>, fault: &str) -> bool {
            let Some(minimum) = self.certify(setup, end) else {
                return false;
            };
            assert!(minimum.steps > 0, "{fault} was taken for a minimum");
            assert!(
                (minimum.nll - self.nll).abs()
                    <= 2.0 * Certificate::OF_THE_LIKELIHOOD.largest_distance,
                "{fault} was led to {} instead of {}",
                minimum.nll,
                self.nll
            );
            true
        }
    }

    #[test]
    fn every_corrupted_end_point_is_found() {
        for (name, model) in [
            ("quick_demo", example("quick_demo")),
            ("kinks", model_of(KINKS)),
            ("empty bins", with_empty_bins()),
        ] {
            let start = model.nominal(1.0);
            let (counts, shifts) = model.expected(&start);
            let expected_data = model.with_data(Some(counts), None, Some(shifts));
            let metric = Metric::from_model(&expected_data, &start, &[]).unwrap();
            let covariance = metric.hessian().clone().try_inverse().unwrap();
            let setup = FitSetup::new(&model, &metric, &[], &model.pois, None).unwrap();

            let toys = generate_toys(&model, 40, 1.0, ToyMode::Frequentist, 5).unwrap();
            let fitted = toys.iter().map(|toy| {
                let toy = toy.to_model(&model);
                let found = fit(&toy, &[], None, &quiet).unwrap();
                CertifiedToy {
                    toy,
                    nll: found.nll,
                    point: found.point,
                }
            });
            let fitted: Vec<CertifiedToy> = fitted.collect();

            let (mut polished, mut refused) = (0, 0);
            for (i, toy) in fitted.iter().enumerate() {
                let minimum = toy.certify(&setup, toy.point.clone());
                let minimum = minimum.expect("the CPU's minimum is one");
                assert!(
                    (minimum.nll - toy.nll).abs()
                        <= Certificate::OF_THE_LIKELIHOOD.largest_distance
                );

                for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                    for k in 0..toy.point.len() {
                        let mut end = toy.point.clone();
                        end[k] = bad;
                        assert!(
                            toy.certify(&setup, end).is_none(),
                            "{name}: {bad} was accepted"
                        );
                    }
                }
                let mut count = |end: Vec<f64>, fault: &str| {
                    if toy.assert_detected(&setup, end, &format!("{name}, toy {i}: {fault}")) {
                        polished += 1;
                    } else {
                        refused += 1;
                    }
                };
                for (position, &k) in metric.free().iter().enumerate() {
                    if minimum.at_bound.contains(&k) {
                        continue;
                    }
                    let sigma = covariance[(position, position)].sqrt();
                    for sigmas in [-3.0, -0.1, -0.01, 0.01, 0.1, 3.0] {
                        let mut end = minimum.point.clone();
                        end[k] =
                            (end[k] + sigmas * sigma).clamp(model.bounds[k].0, model.bounds[k].1);
                        if end[k] != minimum.point[k] {
                            count(end, &format!("{} moved by {sigmas} sigma", model.names[k]));
                        }
                    }
                }
                let other = &fitted[(i + 1) % fitted.len()];
                count(other.point.clone(), "the end point of another toy");
                count(start.clone(), "the start point");
                // the far corner of the ranges, where the likelihood may be infinite
                let corner = model.bounds.iter().map(|&(_, upper)| upper).collect();
                count(corner, "the ends of all ranges");
            }
            println!("{name}: of the wrong end points {polished} were led to the minimum, {refused} refused");
            assert!(polished > 0);
        }
    }

    #[test]
    fn a_likelihood_that_is_no_number_is_no_minimum() {
        let model = model_of(KINKS);
        let start = model.nominal(1.0);
        let metric = Metric::from_model(&model, &start, &[]).unwrap();
        let setup = FitSetup::new(&model, &metric, &[], &model.pois, None).unwrap();
        let flat = vec![0.0; start.len()];
        let mut slope_is_nan = flat.clone();
        slope_is_nan[2] = f64::NAN;
        for (nll, gradient) in [
            (f64::NAN, flat.clone()),
            (f64::INFINITY, flat.clone()),
            (1.0, slope_is_nan),
        ] {
            let likelihood = |_: &[f64]| (nll, gradient.clone());
            assert!(certify(&setup, 32, likelihood, start.clone(), &mut 0).is_err());
        }
    }

    /// Millions of events, and `asym`, a parameter with an asymmetric constraint and no upper end of its range. The
    /// setup is for a point on the side where the constraint is ten times as narrow.
    fn setup_on_the_narrow_side() -> (Model, usize, FitSetup) {
        let mut model = model_of(
            "\
imax 2
jmax 1
kmax *
---
bin         ch1       ch2
observation 5000000   0
---
bin         ch1       ch1       ch2       ch2
process     sig       bkg       sig       bkg
process     0         1         0         1
rate        1000      5000000   0.001     0.001
---
asym        rateParam ch2       bkg       1.0   [0.1,10.0]
asym        param     1.0       -0.1/+1.0
",
        );
        let asym = model.index("asym").unwrap();
        model.bounds[asym] = (0.1, f64::INFINITY);
        let mut below = model.nominal(1.0);
        below[asym] = 0.99;
        let metric = Metric::from_model(&model, &below, &[]).unwrap();
        let setup = FitSetup::new(&model, &metric, &[], &model.pois, None).unwrap();
        (model, asym, setup)
    }

    #[test]
    fn a_large_value_is_not_put_at_an_infinite_end_of_its_range() {
        let (model, asym, setup) = setup_on_the_narrow_side();
        let mut point = model.nominal(1.0);
        point[asym] = 1e39; // infinite in single precision
        setup.snap(&mut point, 32);
        assert_eq!(point[asym], 1e39);
    }

    #[test]
    fn a_toy_on_the_wide_side_of_a_constraint_is_not_certified_too_early() {
        let (model, asym, setup) = setup_on_the_narrow_side();
        let mut observed = model.gobs.clone();
        observed[asym] = 2.0;
        let toy = model.with_data(Some(vec![5_000_000.0, 1.0]), Some(observed), None);
        let exact = fit(&toy, &[], None, &quiet).unwrap();
        assert!(exact.point[asym] > 2.0);

        // The curvature of the setup, 100, says that this is 5e-9 above the minimum, which is allowed. The curvature
        // there is 1, and it is 5e-7.
        let mut end = exact.point.clone();
        end[asym] += 1e-3;
        let minimum = certify(&setup, 32, |point| toy.nll_and_grad(point), end, &mut 0).unwrap();
        assert!(minimum.steps > 0);
        assert!((minimum.point[asym] - exact.point[asym]).abs() <= 2e-4);
        // the last digit of a likelihood of 7e7 is 1.5e-8
        assert!(exact.nll.abs() > 1e7);
        assert!((minimum.nll - exact.nll).abs() <= 2e-8);
    }

    #[test]
    fn a_template_bin_at_its_floor_has_the_slope_of_the_cpu() {
        let mut model = example("quick_demo");
        let template = &mut model.structure_mut().templates[0];
        template.log = false;
        template.h0[0] = 1e-9;
        let morph = &mut template.morphs[0];
        (morph.diff[0], morph.sum[0]) = (0.5, 0.0);
        let nuisance = morph.param;

        let nominal = model.nominal(1.0);
        let expected = deviance_and_gradient(&model, &nominal).1[nuisance];
        assert!(expected.abs() > 1e-6);
        for backend in devices() {
            let engine = Engine::new(&model, backend, &EnsembleMonitor::default()).unwrap();
            let found = engine.device_likelihood(&[model.data_overlay()], &nominal);
            let slope = found.unwrap().gradient[nuisance];
            assert!(
                (slope - expected).abs() <= 1e-5 * (1.0 + expected.abs()),
                "{backend}: {slope} instead of {expected}"
            );
        }
    }
}
