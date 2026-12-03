//! External review repro for REV-STAT-05(b): zero-survival Wald error collapse.
//! usage: ext_p0stat_zero <card> <ntoys> <seed0> <nseeds>
use combine_fit::toys::hybrid_new::{hybrid_new_significance, is_converged, HybridNewOptions, HybridRule, HypoTestPoint};
use combine_fit::toys::test_stats::TailDirection;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    // Part 1: a hypothesis-test point with 0 of N S+B toys beyond q_obs.
    let opts = HybridNewOptions::default();
    println!("defaults: cls_acc={} r_rel_acc={} toys_per_point={} max_iters={}", opts.cls_acc, opts.r_rel_acc, opts.toys_per_point, opts.max_iters);
    for n in [5usize, 20, 100] {
        let q_sb: Vec<f64> = (0..n).map(|i| i as f64 * 0.01).collect(); // all < q_obs = 10
        let q_b: Vec<f64> = (0..n).map(|i| 10.0 + i as f64).collect(); // all >= q_obs
        let pt = HypoTestPoint::from_samples(1.0, 10.0, q_sb, q_b, TailDirection::Right);
        let (v, e) = pt.metric(HybridRule::Cls);
        let cp68 = 1.0 - (1.0 - 0.6827_f64).powf(1.0 / n as f64);
        println!("N={n:4} k=0: CLs={v} err={e}  (Clopper-Pearson 68% upper bound on CLs+b = {cp68:.4}); is_converged(cls_err=err, dr tiny) = {}",
            is_converged(1.0, 1e-6, e, &opts).unwrap());
    }
    // Part 2: hybrid_new_significance on a card.
    let (_c, model) = combine_fit::load(&a[1], "125", &combine_fit::quiet).expect("load");
    let n: usize = a[2].parse().unwrap();
    let s0: u64 = a[3].parse().unwrap();
    let ns: u64 = a[4].parse().unwrap();
    for seed in s0..s0 + ns {
        let o = HybridNewOptions { toys_per_point: n, seed, ..Default::default() };
        let r = hybrid_new_significance(&model, &o).unwrap();
        let k = (r.p_value * n as f64).round();
        println!("seed {seed}: N={n} k={k} p={:.5} p_err={:.5} Z={} Z_err={}", r.p_value, r.p_value_err, r.significance, r.significance_err);
    }
}
