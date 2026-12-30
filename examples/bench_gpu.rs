//! The toys of `HybridNew`, `FeldmanCousins` and `GoodnessOfFit` on the CPU and on other backends: times, and proof
//! that the results are the same.
//!
//! Usage:
//!   cargo run --release --features gpu --example bench_gpu -- [OPTIONS]
//!
//! Options:
//!   --toys LIST      Numbers of toys per ensemble (default: 500,2500,10000)
//!   --cards LIST     Datacards (default: examples/scale_500bin/card.txt,examples/quick_demo/card.txt)
//!   --backends LIST  Backends to compare with the CPU (default: gpu,reference)
//!   --json FILE      Write all numbers to FILE
//!
//! The CPU rows are the usual calculation on all cores. `reference` runs the algorithm of the GPU on the same cores:
//! what it gains comes from the algorithm, and only the rest of what a GPU gains comes from the GPU. The times of the
//! device and of the checks are sums over the batches, of which two can run at the same time.

use std::time::Instant;

use hep_combine::backend::{Backend, EnsembleMonitor, EnsembleStats};
use hep_combine::combine_cli::saturated_gof_with_backend;
use hep_combine::ensemble::Engine;
use hep_combine::toys::{
    eval_hypo_test, feldman_cousins_1d_with_refine, FeldmanCousinsOptions,
    FeldmanCousinsRefineOptions, HybridNewOptions,
};
use hep_combine::{load, quiet, Model};
use serde_json::{json, Value};

/// Fast ensembles are timed several times, for this long.
const REPEAT_FOR_MS: f64 = 1000.0;
const MOST_REPETITIONS: usize = 5;

#[derive(Clone, Copy)]
enum Method {
    HybridNew,
    FeldmanCousins,
    GoodnessOfFit,
}

impl Method {
    const ALL: [Method; 3] = [
        Method::HybridNew,
        Method::FeldmanCousins,
        Method::GoodnessOfFit,
    ];

    fn name(self) -> &'static str {
        match self {
            Method::HybridNew => "HybridNew (LHC, r = 1)",
            Method::FeldmanCousins => "FeldmanCousins (5 points)",
            Method::GoodnessOfFit => "GoodnessOfFit (saturated)",
        }
    }

    /// What the ensemble says about the data.
    fn conclusion_name(self) -> &'static str {
        match self {
            Method::HybridNew => "CLs",
            Method::FeldmanCousins => "p-values",
            Method::GoodnessOfFit => "p-value",
        }
    }

    /// Evaluate an ensemble of `toys` toys.
    fn run(
        self,
        model: &Model,
        toys: usize,
        backend: Backend,
        monitor: &EnsembleMonitor,
    ) -> Result<Outcome, String> {
        match self {
            Method::HybridNew => {
                // a fifth of the toys are background-only
                let options = HybridNewOptions::default()
                    .with_toys_per_point(toys * 4 / 5)
                    .with_backend(backend)
                    .with_monitor(monitor);
                let point = eval_hypo_test(model, 1.0, &options)?;
                Ok(Outcome {
                    conclusions: vec![point.cls],
                    statistics: [point.q_sb, point.q_b].concat(),
                })
            }
            Method::FeldmanCousins => {
                let options = FeldmanCousinsOptions {
                    toys_per_point: toys / 5,
                    points: 5,
                    r_max: 2.0,
                    ..FeldmanCousinsOptions::default()
                };
                let options = options.with_backend(backend).with_monitor(monitor);
                // only the points of the grid, to know the number of toys
                let refine = FeldmanCousinsRefineOptions {
                    auto_extend_upper: false,
                    refine_bisection: false,
                    ..FeldmanCousinsRefineOptions::default()
                };
                let belt = feldman_cousins_1d_with_refine(model, &options, &refine, &quiet)?;
                Ok(Outcome {
                    conclusions: belt.scan.iter().map(|point| point.p_value).collect(),
                    statistics: belt.scan.into_iter().flat_map(|p| p.q_toys).collect(),
                })
            }
            Method::GoodnessOfFit => {
                let found = saturated_gof_with_backend(model, toys, 1, 125.0, backend, monitor)?;
                Ok(Outcome {
                    conclusions: found.p_value.into_iter().collect(),
                    statistics: found.toys,
                })
            }
        }
    }
}

struct Outcome {
    /// The CLs or the p-values.
    conclusions: Vec<f64>,
    /// The test statistics of the toys.
    statistics: Vec<f64>,
}

struct Timed {
    /// The median of the wall-clock times.
    wall_ms: f64,
    outcome: Outcome,
    /// What the backend did in one repetition.
    stats: EnsembleStats,
}

fn timed(method: Method, model: &Model, toys: usize, backend: Backend) -> Result<Timed, String> {
    let mut times = Vec::new();
    loop {
        let monitor = EnsembleMonitor::default();
        let start = Instant::now();
        let outcome = method.run(model, toys, backend, &monitor)?;
        times.push(start.elapsed().as_secs_f64() * 1e3);
        let is_enough = times.iter().sum::<f64>() >= REPEAT_FOR_MS;
        if is_enough || times.len() == MOST_REPETITIONS {
            times.sort_by(f64::total_cmp);
            return Ok(Timed {
                wall_ms: times[times.len() / 2],
                outcome,
                stats: monitor.stats(),
            });
        }
    }
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    let is_paired = a.len() == b.len();
    assert!(is_paired, "the backends have different numbers of toys");
    let differences = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    differences.fold(0.0, f64::max)
}

/// Compare the backends for one ensemble, as rows of a table and as JSON.
fn compare(
    method: Method,
    model: &Model,
    toys: usize,
    backends: &[Backend],
) -> Result<Vec<Value>, String> {
    let cpu = timed(method, model, toys, Backend::Cpu)?;
    let fitted = cpu.outcome.statistics.len();
    println!(
        "| {} | {fitted} | cpu | {:.0} | 1 | | | | | |",
        method.name(),
        cpu.wall_ms
    );
    let mut rows = Vec::new();
    for &backend in backends {
        let device = timed(method, model, toys, backend)?;
        let stats = device.stats;
        let speedup = cpu.wall_ms / device.wall_ms;
        let difference = largest_difference(&cpu.outcome.statistics, &device.outcome.statistics);
        let is_same = cpu.outcome.conclusions == device.outcome.conclusions;
        println!(
            "| | | {backend} | {:.0} | {speedup:.1} | {:.0} | {:.0} | {} / {} / {} / {} | {difference:.1e} | {} {} |",
            device.wall_ms,
            stats.gpu_ms,
            stats.certify_ms,
            stats.certified_direct,
            stats.polished,
            stats.contested_fallback,
            stats.failed_fallback,
            method.conclusion_name(),
            if is_same { "identical" } else { "DIFFERENT" },
        );
        rows.push(json!({
            "method": method.name(),
            "toys": fitted,
            "backend": backend,
            "cpu_wall_ms": cpu.wall_ms,
            "wall_ms": device.wall_ms,
            "speedup": speedup,
            "stats": stats,
            "certified_fraction": stats.certified_fraction(),
            "largest_difference": difference,
            "cpu_conclusions": cpu.outcome.conclusions,
            "conclusions": device.outcome.conclusions,
        }));
    }
    Ok(rows)
}

struct Arguments {
    toys: Vec<usize>,
    cards: Vec<String>,
    backends: Vec<Backend>,
    json: Option<String>,
}

fn parse_arguments() -> Result<Arguments, String> {
    let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/examples");
    let mut arguments = Arguments {
        toys: vec![500, 2_500, 10_000],
        cards: vec![
            format!("{examples}/scale_500bin/card.txt"),
            format!("{examples}/quick_demo/card.txt"),
        ],
        backends: vec![Backend::Gpu, Backend::Reference],
        json: None,
    };
    let mut words = std::env::args().skip(1);
    while let Some(name) = words.next() {
        let value = words.next().ok_or(format!("{name} needs a value"))?;
        let values = value.split(',');
        match name.as_str() {
            "--toys" => {
                let numbers = values.map(|n| n.parse().map_err(|_| format!("--toys: {n}?")));
                arguments.toys = numbers.collect::<Result<_, _>>()?;
            }
            "--cards" => arguments.cards = values.map(String::from).collect(),
            "--backends" => {
                arguments.backends = values.map(str::parse).collect::<Result<_, _>>()?;
            }
            "--json" => arguments.json = Some(value),
            _ => return Err(format!("unknown option {name}")),
        }
    }
    Ok(arguments)
}

fn run() -> Result<(), String> {
    let arguments = parse_arguments()?;
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    println!("CPU: {threads} threads");
    let mut results = Vec::new();
    for card in &arguments.cards {
        let (datacard, model) = load(card, "125", &quiet).map_err(|error| error.to_string())?;
        let model = model.with_combine_ranges(&datacard);
        println!(
            "\n{card}: {} bins, {} parameters\n",
            model.bins.len(),
            model.names.len() + model.bb.iter().filter(|&&has_shift| has_shift).count()
        );
        for &backend in &arguments.backends {
            // the first use compiles the kernels
            let start = Instant::now();
            let engine = Engine::new(&model, backend, &EnsembleMonitor::default())?;
            let ms = start.elapsed().as_secs_f64() * 1e3;
            let device = engine.device();
            println!(
                "{backend}: {}, {} bits (first use, not counted below: {ms:.0} ms)",
                device.name, device.precision_bits
            );
        }
        println!(
            "\n| ensemble | toys | backend | wall ms | speedup | device ms | checks ms \
             | certified / polished / contested / failed | largest difference in q | conclusion |\n\
             |---|---|---|---|---|---|---|---|---|---|"
        );
        for method in Method::ALL {
            for &toys in &arguments.toys {
                let rows = compare(method, &model, toys, &arguments.backends)?;
                results.push(json!({"card": card, "rows": rows}));
            }
        }
    }
    if let Some(path) = arguments.json {
        std::fs::write(&path, format!("{:#}\n", json!(results)))
            .map_err(|error| format!("{path}: {error}"))?;
        println!("\nwrote {path}");
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("bench_gpu: {error}");
        std::process::exit(1);
    }
}
