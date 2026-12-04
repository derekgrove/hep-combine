//! Round 2 track bnb: branch-and-bound soundness against the PATCHED LIBRARY (b58cd41).
//!
//! All solvers are called through the public entry points `fit_discrete_with` /
//! `profile_envelope_1d`; no copy of the algorithm is used.  Model builders are the Round 1
//! builders (`ext_b3b_common.rs`, `ext_b3bnb_twoch.rs`) with one addition (optional MH constraint).
//!
//! usage:
//!   bnb_main two key=value ...          TwoCh scenario (Round 1 counterexamples), 4 strategies
//!   bnb_main camp <family> <n> <seed0>  Round 1 campaign generator (same seeds), 4 strategies
//!   bnb_main profile                    profile_envelope_1d on counterexample 1
//!   bnb_main base3                      crate 27-combination model: BMA under every strategy
#![allow(clippy::all)]
#![allow(dead_code)]

#[path = "bnb_lib/common.rs"]
mod common;
#[path = "bnb_lib/twoch.rs"]
mod twoch;
use common::*;

use std::time::Instant;

use combine_fit::discrete::{
    fit_discrete_with, profile_envelope_1d, DiscreteCandidate, DiscreteFitResult, DiscreteModel,
    DiscreteSlot, EnvelopeStrategy,
};
use combine_fit::fit::Rng;
use combine_fit::parametric::{
    ParamComponent, ParametricChannel, ParametricModel, UnbinnedDataset,
};
use combine_fit::pdfs::{Bernstein, Exponential, Gaussian, ParamRef, Pdf, PowerLaw};

include!("bnb_lib/base3.rs");

pub const STRATS: [(&str, EnvelopeStrategy); 4] = [
    ("Exhaustive", EnvelopeStrategy::Exhaustive),
    ("BranchAndBound", EnvelopeStrategy::BranchAndBound),
    ("Auto", EnvelopeStrategy::Auto),
    ("CoordDescent", EnvelopeStrategy::CoordDescent),
];

fn short_warn(r: &DiscreteFitResult) -> String {
    let v: Vec<String> = r
        .warnings
        .iter()
        .filter(|w| !w.starts_with("BMA weights"))
        .map(|w| w.chars().take(170).collect())
        .collect();
    v.join(" || ")
}

fn fell_back(r: &DiscreteFitResult) -> bool {
    r.warnings.iter().any(|w| w.contains("falling back to Exhaustive"))
}

/// Combinations BnB did not evaluate whose exhaustive penalised NLL is below BnB's winner by > tol.
fn unsound_prunes(exh: &DiscreteFitResult, bnb: &DiscreteFitResult, tol: f64) -> (usize, f64) {
    let mut k = 0;
    let mut worst = 0.0_f64;
    for (c, pen, _, _) in &exh.per_combo_nll {
        if bnb.per_combo_nll.iter().any(|r| &r.0 == c) {
            continue;
        }
        if pen.is_finite() && *pen < bnb.penalized_nll - tol {
            k += 1;
            worst = worst.max(bnb.penalized_nll - pen);
        }
    }
    (k, worst)
}

fn run_all(model: &DiscreteModel, fixed: &[(String, f64)]) -> Vec<(&'static str, DiscreteFitResult, f64)> {
    let opts = default_search_opts();
    let mut out = Vec::new();
    for (name, s) in STRATS {
        let t = Instant::now();
        let r = fit_discrete_with(model, fixed, None, &opts, s, &combine_fit::quiet).unwrap();
        out.push((name, r, t.elapsed().as_secs_f64()));
    }
    out
}

fn two(args: &[String]) {
    let mut cfg = twoch::TwoCh::default();
    for kv in args {
        cfg.apply(kv);
    }
    println!("config: {}", args.join(" "));
    let model = cfg.build();
    let total = model.total_combinations();
    println!("combinations = {total}; Auto.resolve = {:?}", EnvelopeStrategy::Auto.resolve(total));
    let res = run_all(&model, &[]);
    let exh = &res[0].1;
    if std::env::var("BNB_DETAIL").is_ok() {
        let bnb = &res[1].1;
        let truth = if std::env::var("BNB_TRUTH").is_ok() {
            Some(brute_force_truth(&model, &[], &default_search_opts(), 60, 7, &[], total, Some(&exh.per_combo_nll)).unwrap())
        } else {
            None
        };
        println!("  combo        exh_pen(cold)   bnb_pen(evaluated)   truth(multistart, n_basins)");
        for (c, pen, _, conv) in &exh.per_combo_nll {
            let b = bnb.per_combo_nll.iter().find(|r| &r.0 == c).map_or("pruned".to_string(), |r| format!("{:.6}{}", r.1, if r.3 { "" } else { "(nc)" }));
            let t = truth.as_ref().and_then(|t| t.iter().find(|x| &x.combo == c)).map_or(String::new(), |x| format!("{:.6} ({})", x.pen_nll, x.n_basins));
            println!("  {:12} {:.6}{}  {:>20}  {}", fmt_combo(c), pen, if *conv { "" } else { "(nc)" }, b, t);
        }
    }
    for (name, r, t) in &res {
        let (k, w) = unsound_prunes(exh, r, 1e-5);
        println!(
            "{name:15}: winner {} pen_nll = {:.6} evaluated {}/{} resolved={:?} heuristic={} bma_exact={} fallback={} unsound_prunes={} (max {:.4}) d_vs_exh={:+.6} t={:.2}s\n    warnings: {}",
            fmt_combo(&r.best_combo), r.penalized_nll, r.candidates_evaluated, total, r.resolved_strategy,
            r.is_heuristic, r.bma_is_exact, fell_back(r), k, w, r.penalized_nll - exh.penalized_nll, t, short_warn(r)
        );
    }
}

fn camp(family: &str, n: usize, seed0: u64) {
    println!("# label total Auto_resolves exh_pen bnb_pen auto_pen cd_pen d_bnb d_auto d_cd | bnb_eval cd_eval | bnb_resolved bnb_fallback | unsound_prunes max | t_exh t_bnb t_auto t_cd | combos exh bnb cd");
    for i in 0..n {
        let seed = seed0 + i as u64;
        let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xB3B4);
        let g = gen(&mut rng, seed, family);
        let model = match build_gen(&g) {
            Ok(m) => m,
            Err(e) => {
                println!("{} BUILD_ERROR {e}", g.label);
                continue;
            }
        };
        let total = model.total_combinations();
        let opts = default_search_opts();
        let run = || -> Result<String, String> {
            let mut rs = Vec::new();
            for (_, s) in STRATS {
                let t = Instant::now();
                let r = fit_discrete_with(&model, &g.fixed, None, &opts, s, &combine_fit::quiet)?;
                rs.push((r, t.elapsed().as_secs_f64()));
            }
            let (exh, bnb, auto, cd) = (&rs[0].0, &rs[1].0, &rs[2].0, &rs[3].0);
            let (k, w) = unsound_prunes(exh, bnb, 1e-5);
            Ok(format!(
                "{} {} {:?} {:.6} {:.6} {:.6} {:.6} {:+.3e} {:+.3e} {:+.3e} | {} {} | {:?} {} | {} {:.3e} | {:.3} {:.3} {:.3} {:.3} | e{} b{} c{} | fixed={} count={:?} warn={}",
                g.label, total, EnvelopeStrategy::Auto.resolve(total), exh.penalized_nll, bnb.penalized_nll, auto.penalized_nll, cd.penalized_nll,
                bnb.penalized_nll - exh.penalized_nll, auto.penalized_nll - exh.penalized_nll, cd.penalized_nll - exh.penalized_nll,
                bnb.candidates_evaluated, cd.candidates_evaluated, bnb.resolved_strategy, fell_back(bnb) as u8, k, w,
                rs[0].1, rs[1].1, rs[2].1, rs[3].1,
                fmt_combo(&exh.best_combo), fmt_combo(&bnb.best_combo), fmt_combo(&cd.best_combo),
                g.fixed.len(), g.count, short_warn(bnb).replace(' ', "_").chars().take(120).collect::<String>()
            ))
        };
        match run() {
            Ok(s) => println!("{s}"),
            Err(e) => println!("{} ERROR {e}", g.label),
        }
    }
}

fn profile() {
    let mut cfg = twoch::TwoCh::default();
    for kv in ["b_bumps=125:-160", "count=gmn1", "n_a=6", "dfa=0.05"] {
        cfg.apply(kv);
    }
    let model = cfg.build();
    println!("combos = {}", model.total_combinations());
    let pts: Vec<f64> = (0..=60).map(|i| -3.0 + 0.1 * i as f64).collect();
    for (name, strat) in [
        ("Exhaustive", EnvelopeStrategy::Exhaustive),
        ("Auto", EnvelopeStrategy::Auto),
        ("BranchAndBound", EnvelopeStrategy::BranchAndBound),
    ] {
        let t = Instant::now();
        let r = profile_envelope_1d(&model, "r", &pts, &[], strat, &combine_fit::quiet).unwrap();
        let ridx = model.base.index("r").unwrap();
        println!(
            "{name}: best r = {:.5} pen_nll = {:.6} combo {} evaluated {} resolved={:?} bma_exact={} | 68% {:?} | 95% {:?} | {:.2}s",
            r.best_fit.best_fit.point[ridx], r.best_fit.penalized_nll, fmt_combo(&r.best_fit.best_combo),
            r.best_fit.candidates_evaluated, r.resolved_strategy, r.bma_is_exact, r.interval_68, r.interval_95,
            t.elapsed().as_secs_f64()
        );
        println!("   warnings: {:?}", r.warnings.iter().map(|w| w.chars().take(150).collect::<String>()).collect::<Vec<_>>());
        let line: Vec<String> = r
            .points
            .iter()
            .step_by(5)
            .map(|p| format!("{:.1}:{:.3}/{:.3}{}", p.poi_val, p.delta_2nll, p.bma_delta_2nll, fmt_combo(&p.winning_combo)))
            .collect();
        println!("   d2nll/bma: {}", line.join(" "));
    }
}

fn base3() {
    let model = build_3cat_3pdf_model();
    println!("combos = {}", model.total_combinations());
    for (name, r, t) in run_all(&model, &[]) {
        let wmax = r.bma_weights.iter().map(|x| x.1).fold(0.0, f64::max);
        let wwin = r.bma_weights.iter().find(|x| x.0 == r.best_combo).map_or(f64::NAN, |x| x.1);
        println!(
            "{name:15}: winner {} pen {:.6} eval {} resolved={:?} heuristic={} bma_exact={} free_energy={:.4} w_winner={:.3} w_max={:.3} t={:.2}s\n    warnings: {:?}",
            fmt_combo(&r.best_combo), r.penalized_nll, r.candidates_evaluated, r.resolved_strategy, r.is_heuristic,
            r.bma_is_exact, r.bma_free_energy(), wwin, wmax, t,
            r.warnings.iter().map(|w| w.chars().take(200).collect::<String>()).collect::<Vec<_>>()
        );
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("two") => two(&a[2..]),
        Some("camp") => camp(&a[2], a[3].parse().unwrap(), a[4].parse().unwrap()),
        Some("profile") => profile(),
        Some("base3") => base3(),
        Some("relax") => relax(&a[2], &a[3..]),
        Some("part") => part(a[2].parse().unwrap(), a[3].parse().unwrap()),
        Some("needle") => needle(a[2].parse().unwrap(), a[3].parse().unwrap()),
        _ => eprintln!("usage: bnb_main two|camp|profile|base3"),
    }
}

// ------------------------------------------------------------------------------------------
// Round 1 campaign generator, verbatim from ext_b3bnb_main.rs:359-513
// ------------------------------------------------------------------------------------------

// ------------------------------------------------------------------------------------------
// Counting channel (trigger A) exactly as ext_b3a_audit.rs:1089-1137 (one nuisance)
// ------------------------------------------------------------------------------------------
fn add_count(base: &mut combine_fit::parametric::ParametricModel, kind: &str, mask: bool) {
    let gm: Option<u32> = kind.strip_prefix("gmn").map(|t| t.parse().unwrap());
    let alpha = 0.6_f64;
    let rate = match gm {
        Some(k) => alpha * k as f64,
        None => alpha,
    };
    let cols = match gm {
        Some(_) => format!(" - - {alpha}"),
        None => " - - 1.5".to_string(),
    };
    let nuis = match gm {
        Some(k) => format!("fake_stat0 gmN {k}{cols}\n"),
        None => format!("fake_stat0 lnN{cols}\n"),
    };
    let card_text = format!(
        "imax 1\njmax 2\nkmax 1\nbin cnt\nobservation 4\nbin cnt cnt cnt\nprocess sig zz fake0\nprocess 0 1 2\nrate 0.5 3.0 {rate}\n{nuis}"
    );
    let card = combine_fit::datacard::parse("ext_b3bnb_cnt.txt", &card_text).unwrap();
    let cnt = combine_fit::model::Model::new(&card, None).unwrap();
    base.add_binned_template("cnt", cnt).unwrap();
    if mask {
        assert!(base.set_channel_masked("cnt", true));
    }
}

// ------------------------------------------------------------------------------------------
// Random model families
// ------------------------------------------------------------------------------------------
struct Gen {
    label: String,
    spec: ModelSpec,
    fixed: Vec<(String, f64)>,
    count: Option<(String, bool)>,
    formula: usize, // 0 none, 1 = single shared param formula, 2 = cross-channel nbkg ratio
}

fn gen(rng: &mut Rng, seed: u64, family: &str) -> Gen {
    let mut spec = ModelSpec { seed, ..ModelSpec::default() };
    let n_cat = irange(rng, 2, 4);
    let pool = vec![
        Cand::Exp,
        Cand::Pow,
        Cand::Bern(1),
        Cand::Bern(2),
        Cand::Bern(3),
        Cand::Laurent(2),
        Cand::Cheb(2),
        Cand::SumExp2,
        Cand::GausBkg,
    ];
    let mut count = None;
    let mut formula = 0;
    let mut fixed = Vec::new();
    let fam = if family == "mix" {
        pick(rng, &["plain", "nuis", "count", "count", "negpoi", "formula", "twoslot", "hard"]).to_string()
    } else {
        family.to_string()
    };
    if fam == "negpoi" {
        spec.poi_bounds = pick(rng, &[(-5.0, 5.0), (-10.0, 10.0), (-2.0, 3.0)]);
        spec.poi_init = pick(rng, &[1.0, 0.0, -1.0]);
        spec.sig_mode = pick(rng, &[SigMode::Linear, SigMode::Interf, SigMode::Quadratic]);
    } else {
        spec.poi_bounds = pick(rng, &[(-5.0, 10.0), (0.0, 10.0), (0.0, 3.0)]);
    }
    if fam == "nuis" || fam == "formula" || rng.uniform() < 0.2 {
        spec.lumi_sigma = Some(pick(rng, &[0.03, 0.3, 1.0, 3.0]));
    }
    if fam == "nuis" && rng.uniform() < 0.5 {
        spec.jes_sigma = Some(pick(rng, &[0.1, 1.0, 5.0]));
    }
    let same_dir = rng.uniform() < 0.5;
    for ci in 0..n_cat {
        let n_bkg = uni(rng, 150.0, 1500.0).round();
        let mut cat = CatSpec {
            n_bkg,
            truth: random_truth(rng),
            n_bins: irange(rng, 15, 30),
            sig_s: uni(rng, 10.0, 40.0),
            sig_sigma: pick(rng, &[1.5, 2.5]),
            ..CatSpec::default()
        };
        let nc = irange(rng, 2, 4);
        let p: Vec<Cand> = if fam == "hard" { pool.clone() } else { pool[..7].to_vec() };
        cat.cands = random_cands(rng, nc, &p);
        let local_sigma = (n_bkg * 2.0 * cat.sig_sigma / 55.0).sqrt();
        let nsig = pick(rng, &[-2.0, 0.0, 1.0, 2.0, 3.0]) * local_sigma;
        cat.bumps.push(Bump { n: nsig, mean: 125.0, sigma: cat.sig_sigma });
        cat.int_a = uni(rng, -3.0, 3.0);
        if let Some(_) = spec.lumi_sigma {
            let sign = if same_dir || ci % 2 == 0 { 1.0 } else { -1.0 };
            let kappa = pick(rng, &[0.02, 0.05, 0.1]);
            let pull = sign * uni(rng, 0.5, 3.0);
            cat.bkg_norm = BkgNorm::Lumi { b0: n_bkg / (kappa * pull).exp(), kappa };
            cat.kappa_sig = kappa;
            if fam == "formula" && ci < 2 {
                cat.bkg_norm = BkgNorm::Free { init_scale: 1.0 };
            }
        }
        if spec.jes_sigma.is_some() {
            cat.jes_shift = 0.6;
        }
        if fam == "twoslot" && ci == n_cat - 1 {
            let c2 = random_cands(rng, 2, &[Cand::Exp, Cand::Pow, Cand::Bern(2), Cand::Bern(1)]);
            cat.extra = Some((uni(rng, 0.3, 1.0), random_truth(rng), c2));
        }
        spec.cats.push(cat);
    }
    // cap: <= 256 combos
    loop {
        let tot: usize = spec.cats.iter().map(|c| c.cands.len() * c.extra.as_ref().map_or(1, |e| e.2.len())).product();
        if tot <= 256 {
            break;
        }
        let i = spec.cats.iter().enumerate().max_by_key(|(_, c)| c.cands.len()).unwrap().0;
        spec.cats[i].cands.pop();
    }
    if fam == "count" || (fam == "plain" && rng.uniform() < 0.0) {
        count = Some((pick(rng, &["gmn0", "gmn1", "gmn3", "gmn10", "lnn"]).to_string(), rng.uniform() < 0.3));
    }
    if fam == "formula" {
        formula = irange(rng, 1, 2);
    }
    if rng.uniform() < 0.2 {
        fixed.push(("r".to_string(), uni(rng, 0.0, 2.0).clamp(spec.poi_bounds.0, spec.poi_bounds.1)));
    }
    Gen { label: format!("{fam}:s{seed}"), spec, fixed, count, formula }
}

fn build_gen(g: &Gen) -> Result<DiscreteModel, String> {
    let built = build(&g.spec)?;
    let DiscreteModel { mut base, slots } = built.model;
    if let Some((kind, mask)) = &g.count {
        add_count(&mut base, kind, *mask);
    }
    match g.formula {
        1 => {
            // rateParam-style formula constraint on the shared lumi parameter (all channels)
            let l = base.index("lumi").ok_or("no lumi")?;
            let e = combine_fit::formula::parse("@0 - 0.5").map_err(|e| e.to_string())?;
            base.add_formula_constraint("fc_lumi", e, vec![l], 0.7)?;
        }
        2 => {
            // cross-channel ratio constraint nbkg_c0 / nbkg_c1 = R (both free norms)
            let a = base.index("nbkg_c0").ok_or("no nbkg_c0")?;
            let b = base.index("nbkg_c1").ok_or("no nbkg_c1")?;
            let r = base.initial[a] / base.initial[b] * 1.15;
            let e = combine_fit::formula::parse(&format!("@0 - {r} * @1")).map_err(|e| e.to_string())?;
            base.add_formula_constraint("fc_ratio", e, vec![a, b], 0.03 * base.initial[a])?;
        }
        _ => {}
    }
    DiscreteModel::new(base, slots)
}


// ------------------------------------------------------------------------------------------
// bnb track: targeted random family against fit_relaxation_multistart (shared floating MH with
// several narrow bumps, optional MH constraint which disables the 1D MH scan, Bernstein B
// candidates, optional counting channel), compared against Exhaustive through the public API.
// ------------------------------------------------------------------------------------------
fn needle(n: usize, seed0: u64) {
    let opts = default_search_opts();
    println!("# seed total exh_pen bnb_pen d_bnb bnb_eval resolved fallback unsound max | e b | cfg");
    for i in 0..n {
        let seed = seed0 + i as u64;
        let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBB0B);
        let mut kv: Vec<String> = vec!["mh_float=1".into()];
        kv.push(format!("mh_init={:.2}", uni(&mut rng, 115.0, 135.0)));
        kv.push(format!("siga={}", pick(&mut rng, &[0.3, 0.5, 1.0, 2.0])));
        kv.push(format!("sigb={}", pick(&mut rng, &[1.0, 2.0, 4.0, 8.0])));
        let nab = irange(&mut rng, 1, 3);
        let ab: Vec<String> = (0..nab).map(|_| format!("{:.2}:{:.0}", uni(&mut rng, 112.0, 148.0), uni(&mut rng, 30.0, 300.0))).collect();
        kv.push(format!("a_bumps={}", ab.join(",")));
        let nbb = irange(&mut rng, 1, 2);
        let bb: Vec<String> = (0..nbb).map(|_| format!("{:.2}:{:.0}", uni(&mut rng, 112.0, 148.0), uni(&mut rng, 100.0, 1500.0))).collect();
        kv.push(format!("b_bumps={}", bb.join(",")));
        kv.push(format!("sa={:.0}", uni(&mut rng, 50.0, 300.0)));
        kv.push(format!("sb={:.0}", uni(&mut rng, 200.0, 1000.0)));
        kv.push(format!("fa={:.2}", uni(&mut rng, 0.1, 0.9)));
        kv.push(format!("fb={:.2}", uni(&mut rng, 0.3, 1.0)));
        let bbern: usize = pick(&mut rng, &[0, 0, 3, 5]);
        if bbern > 0 {
            kv.push(format!("b_bern={bbern}"));
        }
        let mc: f64 = pick(&mut rng, &[0.0, 0.0, 2.0, 5.0, 10.0]);
        if mc > 0.0 {
            kv.push(format!("mh_con={mc}"));
            kv.push(format!("mh_con_mean={:.2}", uni(&mut rng, 120.0, 130.0)));
        }
        let na: usize = pick(&mut rng, &[1, 1, 2, 3]);
        kv.push(format!("n_a={na}"));
        if na > 1 {
            kv.push(format!("dfa={}", pick(&mut rng, &[0.0, 0.1])));
        }
        if rng.uniform() < 0.25 {
            kv.push(format!("count={}", pick(&mut rng, &["gmn0", "gmn1", "gmn2", "gmn3", "lnn"])));
            if rng.uniform() < 0.5 {
                kv.push("mask_cnt=1".into());
            }
        }
        let mut cfg = twoch::TwoCh::default();
        for x in &kv {
            cfg.apply(x);
        }
        let model = cfg.build();
        let total = model.total_combinations();
        let run = || -> Result<String, String> {
            let exh = fit_discrete_with(&model, &[], None, &opts, EnvelopeStrategy::Exhaustive, &combine_fit::quiet)?;
            let bnb = fit_discrete_with(&model, &[], None, &opts, EnvelopeStrategy::BranchAndBound, &combine_fit::quiet)?;
            let (k, w) = unsound_prunes(&exh, &bnb, 1e-5);
            Ok(format!(
                "s{seed} {total} {:.6} {:.6} {:+.3e} {} {:?} {} {} {:.3e} | e{} b{} | {}",
                exh.penalized_nll, bnb.penalized_nll, bnb.penalized_nll - exh.penalized_nll, bnb.candidates_evaluated,
                bnb.resolved_strategy, fell_back(&bnb) as u8, k, w, fmt_combo(&exh.best_combo), fmt_combo(&bnb.best_combo), kv.join(" ")
            ))
        };
        match run() {
            Ok(s) => println!("{s}"),
            Err(e) => println!("s{seed} ERROR {e} | {}", kv.join(" ")),
        }
    }
}


// ------------------------------------------------------------------------------------------
// relax: DIAGNOSIS ONLY (not used for any verdict). Rebuilds the single-channel relaxations of one
// combination the way src/discrete.rs:1522-1574 describes them (target channel only, constraints
// on used parameters with sigma*sqrt(k), unused parameters fixed at their initial values) and
// minimises each one from many starts, to locate which sub-problem has a basin the library's
// multistart misses. Usage: bnb_main relax <combo e.g. 1,0,0,1> key=value ...
// ------------------------------------------------------------------------------------------
fn chan_params(ch: &ParametricChannel) -> Vec<usize> {
    let mut v = Vec::new();
    match ch {
        ParametricChannel::Unbinned { components, masked, .. } | ParametricChannel::BinnedParametric { components, masked, .. } => {
            if !*masked {
                for c in components {
                    v.extend(c.pdf.active_params());
                    c.yield_ref.collect_params(&mut v);
                }
            }
        }
        ParametricChannel::BinnedTemplate { param_map, .. } => v.extend(param_map.iter().copied()),
    }
    v.sort_unstable();
    v.dedup();
    v
}

fn relax(combo_s: &str, kv: &[String]) {
    use combine_fit::parametric::fit_parametric_with;
    let combo: Vec<usize> = combo_s.split(',').map(|x| x.parse().unwrap()).collect();
    let mut cfg = twoch::TwoCh::default();
    for x in kv {
        cfg.apply(x);
    }
    let model = cfg.build();
    let opts = default_search_opts();
    let (mat, inactive, pen) = model.materialize(&combo).unwrap();
    let full = fit_parametric_with(&mat, &inactive, None, &opts, &combine_fit::quiet).unwrap();
    let (mat0, inactive0, pen0) = model.materialize(&model.default_combo()).unwrap();
    let full0 = fit_parametric_with(&mat0, &inactive0, None, &opts, &combine_fit::quiet).unwrap();
    let mh = mat.index("MH");
    let ri = mat.index("r").unwrap();
    println!("combo {combo:?}: cold full fit pen = {:.6} (raw {:.6}+{pen}) conv={} MH={:?} r={:.4}", full.nll + pen, full.nll, full.converged, mh.map(|i| full.point[i]), full.point[ri]);
    println!("default combo: pen = {:.6} conv={} MH={:?} r={:.4}", full0.nll + pen0, full0.converged, mh.map(|i| full0.point[i]), full0.point[ri]);
    let per: Vec<Vec<usize>> = mat.channels.iter().map(chan_params).collect();
    let mut sum_at_opt = 0.0;
    let mut sum_min = 0.0;
    for (ci, ch) in mat.channels.iter().enumerate() {
        let used = &per[ci];
        if used.is_empty() {
            continue;
        }
        let mut rel = mat.clone();
        rel.channels = vec![ch.clone()];
        rel.formula_constraints.clear();
        rel.constraints = mat
            .constraints
            .iter()
            .filter(|c| used.contains(&c.index))
            .map(|c| {
                let k = per.iter().filter(|u| u.contains(&c.index)).count().max(1) as f64;
                let mut c2 = *c;
                c2.sigma_down *= k.sqrt();
                c2.sigma_up *= k.sqrt();
                c2
            })
            .collect();
        let mut fixed: Vec<(String, f64)> = inactive.clone();
        for p in 0..rel.names.len() {
            if !used.contains(&p) && !fixed.iter().any(|(n, _)| n == &rel.names[p]) {
                fixed.push((rel.names[p].clone(), rel.initial[p]));
            }
        }
        let at_opt = rel.nll(&full.point);
        let mut rows: Vec<(String, f64, Option<f64>)> = Vec::new();
        let mut try_from = |lab: String, st: Option<&[f64]>| {
            if let Ok(f) = fit_parametric_with(&rel, &fixed, st, &opts, &combine_fit::quiet) {
                if f.nll.is_finite() {
                    rows.push((lab, f.nll, mh.map(|i| f.point[i])));
                }
            }
        };
        try_from("init".into(), None);
        try_from("default-combo-opt".into(), Some(&full0.point));
        try_from("this-combo-opt".into(), Some(&full.point));
        if let Some(mi) = mh {
            let mut best_grid = (f64::INFINITY, 0.0);
            for j in 0..=160 {
                let x = 110.0 + 0.25 * j as f64;
                for rv in [full.point[ri], 1.0, 0.0] {
                    let mut st = full.point.clone();
                    st[mi] = x;
                    st[ri] = rv;
                    if let Ok(f) = fit_parametric_with(&rel, &fixed, Some(&st), &opts, &combine_fit::quiet) {
                        if f.nll.is_finite() && f.nll < best_grid.0 {
                            best_grid = (f.nll, f.point[mi]);
                        }
                    }
                }
            }
            rows.push(("MH-grid(483 starts)".into(), best_grid.0, Some(best_grid.1)));
        }
        let mn = rows.iter().map(|r| r.1).fold(f64::INFINITY, f64::min);
        sum_at_opt += at_opt;
        sum_min += mn;
        println!("  channel {ci} '{}': R(theta*) = {:.6}; min over starts = {:.6}", ch.name(), at_opt, mn);
        for (lab, v, m) in rows {
            println!("      {lab:22} {v:.6} MH={m:?}");
        }
    }
    let n_unconstrained_terms: f64 = 0.0;
    println!("sum_c R_c(theta*) = {:.6} (full raw nll {:.6}); sum of per-channel minima = {:.6} ; + penalty {pen} = {:.6}{}", sum_at_opt, full.nll, sum_min, sum_min + pen, n_unconstrained_terms);
}


// ------------------------------------------------------------------------------------------
// part: partition-identity stress. Round 1 generator + 1-3 embedded counting templates of
// random kinds (gmN 0/1/2/3/10, nominal lnN, strongly pulled lnN, lnN named "lumi" shared
// with the parametric channels, a gmN parameter shared by two templates), each masked with
// probability 1/2; optional orphan constrained parameter; optional formula constraint spanning
// a template parameter and a parametric parameter; optional fixed r.
// ------------------------------------------------------------------------------------------
fn add_cnt(base: &mut combine_fit::parametric::ParametricModel, name: &str, kind: &str, mask: bool) {
    let alpha = 0.6_f64;
    let (rate, nuis, obs) = match kind {
        k if k.starts_with("gmn") && k != "gmnshared" => {
            let n: u32 = k[3..].parse().unwrap();
            (alpha * n as f64, format!("{name}_stat gmN {n} - - {alpha}\n"), 4.0)
        }
        "gmnshared" => (alpha * 2.0, format!("shared_stat gmN 2 - - {alpha}\n"), 4.0),
        "lnn" => (alpha, format!("{name}_lnn lnN - - 1.5\n"), 4.0),
        "lnnpulled" => (alpha, format!("{name}_lnn lnN - 1.3 1.5\n"), 14.0),
        "lnnlumi" => (alpha, "lumi lnN 1.05 1.05 1.05\n".to_string(), 9.0),
        other => panic!("{other}"),
    };
    let card_text = format!(
        "imax 1\njmax 2\nkmax 1\nbin {name}\nobservation {obs}\nbin {name} {name} {name}\nprocess sig zz fake0\nprocess 0 1 2\nrate 0.5 3.0 {rate}\n{nuis}"
    );
    let card = combine_fit::datacard::parse("bnb_part.txt", &card_text).unwrap();
    let m = combine_fit::model::Model::new(&card, None).unwrap();
    base.add_binned_template(name, m).unwrap();
    if mask {
        assert!(base.set_channel_masked(name, true));
    }
}

fn part(n: usize, seed0: u64) {
    let opts = default_search_opts();
    println!("# label total exh_pen bnb_pen d_bnb bnb_eval resolved fallback unsound max | e b | extras");
    for i in 0..n {
        let seed = seed0 + i as u64;
        let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x9A97);
        let fam = pick(&mut rng, &["plain", "nuis", "negpoi", "formula", "twoslot", "nuis"]);
        let mut g = gen(&mut rng, seed, fam);
        g.count = None;
        let built = match build_gen(&g) {
            Ok(m) => m,
            Err(e) => {
                println!("{} BUILD_ERROR {e}", g.label);
                continue;
            }
        };
        let DiscreteModel { mut base, slots } = built;
        let mut extras: Vec<String> = Vec::new();
        let ncnt = irange(&mut rng, 1, 3);
        let mut used_shared = 0;
        for j in 0..ncnt {
            let mut kind = pick(&mut rng, &["gmn0", "gmn1", "gmn2", "gmn3", "gmn10", "lnn", "lnnpulled", "lnnlumi", "gmnshared"]);
            if kind == "lnnlumi" && base.index("lumi").is_none() {
                kind = "lnnpulled";
            }
            if kind == "gmnshared" {
                used_shared += 1;
            }
            let mask = rng.uniform() < 0.5;
            add_cnt(&mut base, &format!("cnt{j}"), kind, mask);
            extras.push(format!("cnt{j}:{kind}:{}", if mask { "M" } else { "U" }));
        }
        if used_shared == 1 {
            // make the shared gmN really shared by a second template
            let mask = rng.uniform() < 0.5;
            add_cnt(&mut base, "cntS", "gmnshared", mask);
            extras.push(format!("cntS:gmnshared:{}", if mask { "M" } else { "U" }));
        }
        if rng.uniform() < 0.3 {
            let o = base.add_param("orphan", 0.7, (-5.0, 5.0)).unwrap();
            base.add_gaussian_constraint(o, 0.2, 1.0).unwrap();
            extras.push("orphan".into());
        }
        if rng.uniform() < 0.3 {
            // formula constraint spanning a template parameter and a parametric parameter
            let tp = base.names.iter().position(|n| n.ends_with("_lnn") || n.ends_with("_stat") || n == "shared_stat");
            let pp = base.index("lumi").or_else(|| base.index("nbkg_c0"));
            if let (Some(a), Some(b)) = (tp, pp) {
                let e = combine_fit::formula::parse("@0 - 0.001 * @1").unwrap();
                base.add_formula_constraint("fc_span", e, vec![a, b], 2.0).unwrap();
                extras.push(format!("fc_span({},{})", base.names[a], base.names[b]));
            }
        }
        let model = match DiscreteModel::new(base, slots) {
            Ok(m) => m,
            Err(e) => {
                println!("{} BUILD_ERROR {e}", g.label);
                continue;
            }
        };
        let total = model.total_combinations();
        let run = || -> Result<String, String> {
            let exh = fit_discrete_with(&model, &g.fixed, None, &opts, EnvelopeStrategy::Exhaustive, &combine_fit::quiet)?;
            let bnb = fit_discrete_with(&model, &g.fixed, None, &opts, EnvelopeStrategy::BranchAndBound, &combine_fit::quiet)?;
            let (k, w) = unsound_prunes(&exh, &bnb, 1e-5);
            Ok(format!(
                "{} {total} {:.6} {:.6} {:+.3e} {} {:?} {} {} {:.3e} | e{} b{} | fixed={} {}",
                g.label, exh.penalized_nll, bnb.penalized_nll, bnb.penalized_nll - exh.penalized_nll, bnb.candidates_evaluated,
                bnb.resolved_strategy, fell_back(&bnb) as u8, k, w, fmt_combo(&exh.best_combo), fmt_combo(&bnb.best_combo),
                g.fixed.len(), extras.join(" ")
            ))
        };
        match run() {
            Ok(s) => println!("{s}"),
            Err(e) => println!("{} ERROR {e} | {}", g.label, extras.join(" ")),
        }
    }
}
