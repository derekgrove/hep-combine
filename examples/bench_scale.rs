//! Scale performance benchmark harness for `hep-combine` (`examples/scale_500bin/card.txt`).
//!
//! Measures and prints all six Wave 0 / Wave 2 benchmark metrics from `17_measurements.md`:
//!   1. Single global ML `fit`
//!   2. Warm-started fixed-`r` profile scan over `r = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]`
//!   3. Asymptotic CLs `limits` (observed + all 5 expected quantiles)
//!   4. Full nuisance `impacts`
//!   5. 50-point 1D `MultiDimFit` grid scan over `r in [0.0, 2.0]`
//!   6. 500-toy `HybridNew` single hypothesis-test point at `r = 1.0` (fixed seed)
//!
//! Usage:
//!   cargo run --release --example bench_scale -- [CARD_PATH] [OPTIONS]
//!
//! Options:
//!   --json <PATH>         Write machine-readable JSON benchmark report to PATH
//!   --mass <MASS>         Value of $MASS for shapes expansion (default: 125)
//!   --grid-points <N>     Number of 1D MultiDimFit grid points (default: 50)
//!   --hybrid-toys <N>     Number of S+B toys for HybridNew point at r=1.0 (default: 500)
//!   --skip-impacts        Skip the full impacts benchmark
//!   --skip-hybrid         Skip the HybridNew toy benchmark
//!   --quick               Fast smoke preset (--skip-impacts --hybrid-toys 50)
//!   -h, --help            Show this help message

use std::cell::RefCell;
use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use hep_combine::fit::{fit, minimize, Metric};
use hep_combine::impacts::impacts;
use hep_combine::multidim::{multi_dim_fit, MultiDimAlgo, MultiDimOptions};
use hep_combine::stats::{limits_with, LimitsOptions, QUANTILES};
use hep_combine::toys::hybrid_new::{eval_hypo_test, HybridNewOptions, HybridRule};
use hep_combine::toys::{TestStatKind, ToyMode};
use hep_combine::{load, quiet, Model};
use serde_json::{json, Value};

const DEFAULT_CARD: &str = "examples/scale_500bin/card.txt";
const PROFILE_R_GRID: [f64; 8] = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0];
const HYBRID_R: f64 = 1.0;
const HYBRID_SEED: u64 = 123_456;

struct CliArgs {
    card: String,
    mass: String,
    json_out: Option<String>,
    grid_points: usize,
    hybrid_toys: usize,
    skip_impacts: bool,
    skip_hybrid: bool,
}

fn print_usage() {
    eprintln!(
        "Usage: bench_scale [CARD_PATH] [OPTIONS]\n\
         \n\
         Default CARD_PATH: {DEFAULT_CARD}\n\
         \n\
         Options:\n\
           --json <PATH>         Emit machine-readable baseline JSON\n\
           --mass <MASS>         Value of $MASS for shapes expansion (default: 125)\n\
           --grid-points <N>     Number of 1D MultiDimFit grid points (default: 50)\n\
           --hybrid-toys <N>     Number of S+B toys for HybridNew at r=1.0 (default: 500)\n\
           --skip-impacts        Skip metric 4 (full impacts)\n\
           --skip-hybrid         Skip metric 6 (HybridNew toys)\n\
           --quick               Smoke mode (--skip-impacts --hybrid-toys 50)\n\
           -h, --help            Print this message"
    );
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let mut card: Option<String> = None;
    let mut mass = String::from("125");
    let mut json_out: Option<String> = None;
    let mut grid_points: usize = 50;
    let mut hybrid_toys: usize = 500;
    let mut skip_impacts = false;
    let mut skip_hybrid = false;

    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            "--json" => {
                let path = it.next().ok_or("--json requires a file path")?;
                json_out = Some(path);
            }
            "--mass" => {
                mass = it.next().ok_or("--mass requires a value")?;
            }
            "--grid-points" => {
                let raw = it.next().ok_or("--grid-points requires an integer")?;
                grid_points = raw
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --grid-points '{raw}': {e}"))?;
                if grid_points < 2 {
                    return Err("--grid-points must be >= 2".into());
                }
            }
            "--hybrid-toys" => {
                let raw = it.next().ok_or("--hybrid-toys requires an integer")?;
                hybrid_toys = raw
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --hybrid-toys '{raw}': {e}"))?;
                if hybrid_toys == 0 {
                    return Err("--hybrid-toys must be >= 1".into());
                }
            }
            "--skip-impacts" => skip_impacts = true,
            "--skip-hybrid" => skip_hybrid = true,
            "--quick" => {
                skip_impacts = true;
                hybrid_toys = 50;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown flag '{other}' (use --help)"));
            }
            positional => {
                if card.is_some() {
                    return Err(format!(
                        "unexpected extra positional argument '{positional}'"
                    ));
                }
                card = Some(positional.to_string());
            }
        }
    }

    Ok(Some(CliArgs {
        card: card.unwrap_or_else(|| DEFAULT_CARD.to_string()),
        mass,
        json_out,
        grid_points,
        hybrid_toys,
        skip_impacts,
        skip_hybrid,
    }))
}

#[derive(Default)]
struct FitLogStats {
    lbfgs_iters: usize,
    newton_steps: usize,
}

fn parse_fit_log(lines: &[String]) -> FitLogStats {
    let mut stats = FitLogStats::default();
    for line in lines {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("L-BFGS-B:") {
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(n) = tok.parse::<usize>() {
                    stats.lbfgs_iters = n;
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("Newton:") {
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(n) = tok.parse::<usize>() {
                    stats.newton_steps = n;
                }
            }
        }
    }
    stats
}

fn fit_with_log_stats(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
) -> Result<(hep_combine::FitResult, FitLogStats), String> {
    let captured: RefCell<Vec<String>> = RefCell::new(Vec::new());
    let log = |line: &str| captured.borrow_mut().push(line.to_string());
    let res = fit(model, fixed, start, &log)?;
    let stats = parse_fit_log(&captured.borrow());
    Ok((res, stats))
}

fn bench_nll_only_us(model: &Model, point: &[f64], iters: usize) -> f64 {
    let _ = model.nll(point);
    let t0 = Instant::now();
    let mut acc = 0.0_f64;
    for _ in 0..iters {
        acc += model.nll(point);
    }
    let dt_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    std::hint::black_box(acc);
    dt_us
}

fn bench_nll_and_grad_us(model: &Model, point: &[f64], iters: usize) -> f64 {
    // Warm up once before timing.
    let _ = model.nll_and_grad(point);
    let t0 = Instant::now();
    let mut acc = 0.0_f64;
    for _ in 0..iters {
        let (v, g) = model.nll_and_grad(point);
        acc += v + g.first().copied().unwrap_or(0.0);
    }
    let dt_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    std::hint::black_box(acc);
    dt_us
}

fn run() -> Result<(), String> {
    let Some(args) = parse_args()? else {
        return Ok(());
    };

    let t_load = Instant::now();
    let (card, base_model) = load(&args.card, &args.mass, &quiet)?;
    let model = base_model.with_combine_ranges(&card);
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let n_bins = model.bins.len();
    let n_cells = model.cells.len();
    let n_params = model.names.len();
    let n_bb_bins = model.bb.iter().filter(|&&b| b).count();
    let n_threads = rayon::current_num_threads();

    println!("========================================================================");
    println!("hep-combine Wave 0 / Wave 2 Scale Benchmark Harness");
    println!("========================================================================");
    println!("Card       : {} (mass={})", args.card, args.mass);
    println!(
        "Model      : {} bins, {} cells, {} explicit params ({} BB-lite bins)",
        n_bins, n_cells, n_params, n_bb_bins
    );
    println!("Threads    : {} (rayon pool)", n_threads);
    println!("Load time  : {:.2} ms", load_ms);
    println!("------------------------------------------------------------------------");

    // ------------------------------------------------------------------------
    // Metric 1: Single global ML fit
    // ------------------------------------------------------------------------
    let t1 = Instant::now();
    let (global_fit, global_log) = fit_with_log_stats(&model, &[], None)?;
    let fit_wall_ms = t1.elapsed().as_secs_f64() * 1e3;

    let poi_idx = model.primary_poi();
    let r_hat = global_fit.point[poi_idx];
    let r_pos = global_fit
        .names
        .iter()
        .position(|n| n == &model.poi)
        .ok_or("POI missing from global fit free parameters")?;
    let r_err = global_fit.errors[r_pos];
    let kernel_us = bench_nll_and_grad_us(&model, &global_fit.point, 50);
    let kernel_nll_us = bench_nll_only_us(&model, &global_fit.point, 50);

    println!(
        "[1/6] Global fit       : {:8.2} ms | r = {:.6} +/- {:.6} | NLL = {:.6} | EDM = {:.2e} | L-BFGS {} it, Newton {} st",
        fit_wall_ms,
        r_hat,
        r_err,
        global_fit.nll,
        global_fit.edm,
        global_log.lbfgs_iters,
        global_log.newton_steps
    );
    println!(
        "      Kernel nll+grad  : {:8.2} us/eval | nll-only: {:8.2} us/eval ({:.2}x)",
        kernel_us,
        kernel_nll_us,
        kernel_us / kernel_nll_us.max(1e-9)
    );

    // ------------------------------------------------------------------------
    // Metric 2: Fixed-r profile scan over r = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    // Uses cached exact-HVP Metric + covariance-free Hessian-preconditioned minimize (`PERF-01`/`02`).
    // ------------------------------------------------------------------------
    let t_metric = Instant::now();
    let metric = Metric::from_model(&model, &global_fit.point, &[]);
    let metric_ms = t_metric.elapsed().as_secs_f64() * 1e3;

    let mut prev_point = global_fit.point.clone();
    let mut profile_entries: Vec<Value> = Vec::with_capacity(PROFILE_R_GRID.len());
    let mut profile_total_evals: usize = 0;
    let mut profile_nll_sum: f64 = 0.0;
    let mut profile_worst_nll: f64 = f64::NEG_INFINITY;
    let mut profile_all_converged = true;

    let t2 = Instant::now();
    for &r_val in &PROFILE_R_GRID {
        let fixed = [(model.poi.clone(), r_val)];
        let tp = Instant::now();
        let pfit = minimize(&model, &fixed, Some(&prev_point), metric.as_ref())?;
        let pt_ms = tp.elapsed().as_secs_f64() * 1e3;
        prev_point = pfit.point.clone();
        profile_total_evals += pfit.evaluations;
        profile_nll_sum += pfit.nll;
        profile_worst_nll = profile_worst_nll.max(pfit.nll);
        profile_all_converged &= pfit.converged;

        profile_entries.push(json!({
            "r": r_val,
            "wall_ms": pt_ms,
            "nll": pfit.nll,
            "delta_nll": (pfit.nll - global_fit.nll).max(0.0),
            "converged": pfit.converged,
            "evaluations": pfit.evaluations,
        }));
    }
    let profile_total_ms = t2.elapsed().as_secs_f64() * 1e3;
    let profile_mean_ms = profile_total_ms / (PROFILE_R_GRID.len() as f64);
    let profile_mean_evals = (profile_total_evals as f64) / (PROFILE_R_GRID.len() as f64);

    println!(
        "[2/6] Profile scan (8) : {:8.2} ms total ({:.2} ms/pt; metric {:.2} ms) | worst NLL = {:.6} | sum = {:.4} | mean {:.2} evals/pt",
        profile_total_ms,
        profile_mean_ms,
        metric_ms,
        profile_worst_nll,
        profile_nll_sum,
        profile_mean_evals
    );

    // ------------------------------------------------------------------------
    // Metric 3: Asymptotic limits (observed + 5 expected quantiles)
    // ------------------------------------------------------------------------
    let t3 = Instant::now();
    let lim = limits_with(&model, &LimitsOptions::default(), &quiet)?;
    let limits_wall_ms = t3.elapsed().as_secs_f64() * 1e3;
    let exp_median = lim.expected[2];
    let obs_lim = lim.observed.unwrap_or(f64::NAN);

    println!(
        "[3/6] AsymptoticLimits : {:8.2} ms | obs = {:.6} | exp0 = {:.6} [{:.4}, {:.4}, {:.4}, {:.4}, {:.4}]",
        limits_wall_ms,
        obs_lim,
        exp_median,
        lim.expected[0],
        lim.expected[1],
        lim.expected[2],
        lim.expected[3],
        lim.expected[4]
    );

    let mut expected_map = serde_json::Map::new();
    for (i, (key, _)) in QUANTILES.iter().enumerate() {
        expected_map.insert((*key).to_string(), json!(lim.expected[i]));
    }

    // ------------------------------------------------------------------------
    // Metric 4: Full nuisance impacts
    // ------------------------------------------------------------------------
    let impacts_json = if args.skip_impacts {
        println!("[4/6] Impacts          :  SKIPPED (--skip-impacts / --quick)");
        json!({ "skipped": true })
    } else {
        let t4 = Instant::now();
        let imp = impacts(&model, 0.0, &[], None, &quiet)?;
        let impacts_wall_ms = t4.elapsed().as_secs_f64() * 1e3;
        let top = imp.params.first();
        let (top_name, top_val) = match top {
            Some(p) => (p.name.clone(), p.impact),
            None => (String::from("<none>"), 0.0),
        };
        println!(
            "[4/6] Impacts ({:2} NP)  : {:8.2} ms | top = {} (impact_r = {:.6}) | r = {:.4} -{:.4}/+{:.4}",
            imp.params.len(),
            impacts_wall_ms,
            top_name,
            top_val,
            imp.poi_fit[1],
            imp.poi_fit[1] - imp.poi_fit[0],
            imp.poi_fit[2] - imp.poi_fit[1]
        );
        let top5: Vec<Value> = imp
            .params
            .iter()
            .take(5)
            .map(|p| {
                json!({
                    "name": p.name,
                    "impact": p.impact,
                    "fit": p.fit,
                    "r": p.r,
                })
            })
            .collect();
        json!({
            "skipped": false,
            "wall_ms": impacts_wall_ms,
            "n_nuisances": imp.params.len(),
            "poi_fit": imp.poi_fit,
            "top_param": top_name,
            "top_impact": top_val,
            "top5": top5,
        })
    };

    // ------------------------------------------------------------------------
    // Metric 5: 50-point 1D MultiDimFit grid scan over r in [0.0, 2.0]
    // ------------------------------------------------------------------------
    let mut grid_model = model.clone();
    grid_model.bounds[poi_idx] = (0.0, 2.0);
    let grid_opts = MultiDimOptions {
        algo: MultiDimAlgo::Grid,
        points: args.grid_points,
        align_edges: true,
        ..MultiDimOptions::default()
    };
    let t5 = Instant::now();
    let grid_res = multi_dim_fit(&grid_model, &grid_opts, &quiet)?;
    let grid_wall_ms = t5.elapsed().as_secs_f64() * 1e3;
    let scan_pts = &grid_res.points[1..];
    let grid_converged = scan_pts.iter().filter(|p| p.converged).count();
    let grid_max_dnll = scan_pts.iter().map(|p| p.delta_nll).fold(0.0_f64, f64::max);
    let grid_dnll_sum: f64 = scan_pts.iter().map(|p| p.delta_nll).sum();

    println!(
        "[5/6] MultiDimGrid({:2}) : {:8.2} ms ({:.2} ms/pt) | converged = {}/{} | max dNLL = {:.6} | sum dNLL = {:.4}",
        scan_pts.len(),
        grid_wall_ms,
        grid_wall_ms / (scan_pts.len().max(1) as f64),
        grid_converged,
        scan_pts.len(),
        grid_max_dnll,
        grid_dnll_sum
    );

    // ------------------------------------------------------------------------
    // Metric 6: 500-toy HybridNew single point at r = 1.0 (fixed seed)
    // ------------------------------------------------------------------------
    let hybrid_json = if args.skip_hybrid {
        println!("[6/6] HybridNew        :  SKIPPED (--skip-hybrid)");
        json!({ "skipped": true })
    } else {
        let hyb_opts = HybridNewOptions {
            test_stat: TestStatKind::Lhc,
            toy_mode: ToyMode::Frequentist,
            rule: HybridRule::Cls,
            toys_per_point: args.hybrid_toys,
            seed: HYBRID_SEED,
            full_b_toys: false,
            ..HybridNewOptions::default()
        };
        let t6 = Instant::now();
        let pt = eval_hypo_test(&model, HYBRID_R, &hyb_opts)?;
        let hybrid_wall_ms = t6.elapsed().as_secs_f64() * 1e3;

        println!(
            "[6/6] HybridNew ({:3}t) : {:8.2} ms | r = {:.2} | CLs = {:.5} +/- {:.5} | CLb = {:.5} +/- {:.5} | q_obs = {:.5} (S+B={}, B={})",
            args.hybrid_toys,
            hybrid_wall_ms,
            pt.r,
            pt.cls,
            pt.cls_err,
            pt.clb,
            pt.clb_err,
            pt.q_obs,
            pt.q_sb.len(),
            pt.q_b.len()
        );
        json!({
            "skipped": false,
            "wall_ms": hybrid_wall_ms,
            "r": pt.r,
            "seed": HYBRID_SEED,
            "toys_per_point": args.hybrid_toys,
            "n_sb_toys": pt.q_sb.len(),
            "n_b_toys": pt.q_b.len(),
            "q_obs": pt.q_obs,
            "cls": pt.cls,
            "cls_err": pt.cls_err,
            "clb": pt.clb,
            "clb_err": pt.clb_err,
            "clsb": pt.clsb,
            "clsb_err": pt.clsb_err,
        })
    };

    println!("========================================================================");

    let report = json!({
        "schema_version": "1.0.0",
        "crate_version": env!("CARGO_PKG_VERSION"),
        "card": args.card,
        "mass": args.mass,
        "rayon_threads": n_threads,
        "model": {
            "n_bins": n_bins,
            "n_cells": n_cells,
            "n_params": n_params,
            "n_bb_bins": n_bb_bins,
            "load_ms": load_ms,
            "nll_and_grad_us": kernel_us,
            "nll_only_us": kernel_nll_us,
        },
        "metrics": {
            "global_fit": {
                "wall_ms": fit_wall_ms,
                "internal_ms": global_fit.seconds * 1e3,
                "nll": global_fit.nll,
                "r_hat": r_hat,
                "r_err": r_err,
                "edm": global_fit.edm,
                "converged": global_fit.converged,
                "lbfgs_iters": global_log.lbfgs_iters,
                "newton_steps": global_log.newton_steps,
            },
            "profile_scan": {
                "r_grid": PROFILE_R_GRID,
                "metric_build_ms": metric_ms,
                "total_wall_ms": profile_total_ms,
                "mean_ms_per_point": profile_mean_ms,
                "worst_nll": profile_worst_nll,
                "nll_checksum": profile_nll_sum,
                "all_converged": profile_all_converged,
                "total_evaluations": profile_total_evals,
                "mean_evaluations": profile_mean_evals,
                "points": profile_entries,
            },
            "asymptotic_limits": {
                "wall_ms": limits_wall_ms,
                "observed": obs_lim,
                "expected_median": exp_median,
                "expected": Value::Object(expected_map),
            },
            "impacts": impacts_json,
            "multidim_grid": {
                "wall_ms": grid_wall_ms,
                "r_min": 0.0,
                "r_max": 2.0,
                "points": scan_pts.len(),
                "converged": grid_converged,
                "best_r": grid_res.best_poi_values[0],
                "best_nll": grid_res.best_nll,
                "max_delta_nll": grid_max_dnll,
                "delta_nll_checksum": grid_dnll_sum,
            },
            "hybrid_new": hybrid_json,
        }
    });

    if let Some(ref out_path) = args.json_out {
        let p = Path::new(out_path);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize benchmark JSON: {e}"))?;
        fs::write(p, format!("{body}\n"))
            .map_err(|e| format!("failed to write {}: {e}", p.display()))?;
        println!("Wrote JSON baseline to {}", p.display());
    }

    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("bench_scale error: {err}");
            ExitCode::FAILURE
        }
    }
}
