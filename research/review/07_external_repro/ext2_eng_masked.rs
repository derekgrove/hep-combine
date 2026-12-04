//! T1/eng: masked-channel propagation must not depend on the masked channel's hidden observed counts.
//! usage: eng_masked <card> <masked channel>
//! Prints (full precision) propagate_all_masked_channels + per-bin BinTotal background for the masked channel,
//! from the s+b fit and the b-only fit (r fixed 0), dense and matrix-free (cov None), plus global impacts JSON.
use combine_fit::global_impacts::*;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (_c, mut model) = combine_fit::load(&a[1], "125", &combine_fit::quiet).expect("load");
    combine_fit::transfer::apply_channel_masks(&mut model, &[(a[2].clone(), true)]).expect("mask");
    let poi = model.primary_poi();
    let rname = model.names[poi].clone();
    for (tag, fixed) in [("fit_s", vec![]), ("fit_b", vec![(rname.clone(), 0.0)])] {
        let res = combine_fit::fit(&model, &fixed, None, &combine_fit::quiet).expect("fit");
        let mut specs = vec![];
        for (b, nm) in model.bins.iter().enumerate() {
            if model.channel_mask[b] {
                specs.push(DerivedObservableSpec::BinTotal { name: format!("bin:{nm}/bkg"), bin: nm.clone(), include_signal: false, include_background: true });
            }
        }
        let dense = propagate_masked_observables_from_fit(&model, &res, &specs).expect("prop");
        let fixed_idx: Vec<usize> = (0..model.names.len()).filter(|&k| !res.names.contains(&model.names[k]) || res.at_bound.contains(&model.names[k])).collect();
        let mf = propagate_masked_observables(&model, &res.point, &fixed_idx, None, &specs).expect("prop mf");
        for (d, m) in dense.observables.iter().zip(&mf.observables) {
            println!("{tag} {:<16} value {:.10} error dense {:.10} (param {:.10}, mc {:.10}) | matrix-free {:.10}", d.name, d.value, d.error, d.param_error, d.mc_stat_error, m.error);
        }
        let all = propagate_all_masked_channels(&model, &res.point, &fixed_idx, None).expect("all");
        println!("{tag} ALL {}", all.to_json());
        if tag == "fit_s" {
            let gi = global_observable_impacts_from_fit(&model, &res, &rname).expect("gi");
            println!("{tag} GI {}", gi.to_json());
        }
    }
}
