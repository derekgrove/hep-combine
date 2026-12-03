//! External review repro for REV-STAT-05(e): LEP test statistic depends on each toy's global observables.
//! usage: ext_p0stat_lep <card>
use combine_fit::toys::hybrid_new::{eval_hypo_test, HybridNewOptions};
use combine_fit::toys::test_stats::{evaluate_test_stat, evaluate_test_stat_with_nuisances, TestStatKind};
use combine_fit::toys::ToyMode;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (_c, model) = combine_fit::load(&a[1], "125", &combine_fit::quiet).expect("load");
    let mu = 1.0;
    let data_nom = model.nominal(0.0);
    println!("data gobs = {:?}; names = {:?}", model.gobs, model.names);
    // Same observed counts, shifted global observable: emulates one frequentist toy.
    for g in [-1.0, 0.0, 1.0] {
        let mut gobs = model.gobs.clone(); gobs[0] = g;
        let toy = model.with_data(None, Some(gobs), None);
        let q_default = evaluate_test_stat(&toy, TestStatKind::Lep, mu).unwrap();
        let q_fixed = evaluate_test_stat_with_nuisances(&toy, TestStatKind::Lep, mu, Some(&data_nom)).unwrap();
        println!("same n_obs, gobs[0]={g:+.1}: q_LEP(default path) = {q_default:.6}   q_LEP(nuisances fixed at data nominal) = {q_fixed:.6}");
    }
    // End to end: distinct q values among toys. A one-bin card with nuisances held fixed gives q = f(n) only.
    for (label, mode) in [("Frequentist", ToyMode::Frequentist), ("PriorPredictive", ToyMode::PriorPredictive)] {
        let o = HybridNewOptions { test_stat: TestStatKind::Lep, toy_mode: mode, toys_per_point: 400, seed: 7, ..Default::default() };
        let pt = eval_hypo_test(&model, mu, &o).unwrap();
        let mut v: Vec<f64> = pt.q_sb.iter().map(|q| (q * 1e9).round() / 1e9).collect();
        v.sort_by(|a, b| a.total_cmp(b)); v.dedup();
        println!("{label:16}: {} S+B toys -> {} distinct q_LEP values; CLs={:.4} CLs+b={:.4} CLb={:.4}", pt.q_sb.len(), v.len(), pt.cls, pt.clsb, pt.clb);
    }
}
