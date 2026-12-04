//! T4 (pdf) Round 2: 2D / 3D unbinned Asimov at b58cd41 — where is the boundary between "works" and
//! "refuses", how loud is the refusal, how long does it take, and is the median right when it works.
//! usage: pdf_nd <ndim> <res_frac> <mx> <my> [<mz>] [limit:0|1]
//! Domains x in [100,200] (lam -0.02), y in [0,200] (lam -0.01), z in [0,100] (lam -0.015); S = 100, NB = 1e5.
use combine_fit::parametric::{
    asymptotic_limits_parametric, generate_asimov_parametric_at, ParamComponent, ParametricChannel,
    ParametricModel, UnbinnedDataset,
};
use combine_fit::pdfs::{Exponential, Gaussian, ParamRef, Pdf, ProdPdf};
use combine_fit::stats::LimitsOptions;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let nd: usize = a[1].parse().unwrap();
    let rf: f64 = a[2].parse().unwrap();
    let means: Vec<f64> = (0..nd).map(|k| a[3 + k].parse().unwrap()).collect();
    let do_lim = a.get(3 + nd).map(|v| v == "1").unwrap_or(false);
    let doms = [(100.0, 200.0, -0.02), (0.0, 200.0, -0.01), (0.0, 100.0, -0.015)];
    let mut m = ParametricModel::new();
    let r = m.add_poi("r", 1.0, (0.0, 1e9)).unwrap();
    let s = m.add_constant_param("S", 100.0).unwrap();
    let b = m.add_constant_param("NB", 1e5).unwrap();
    let sig = Pdf::Prod(ProdPdf::factorized(
        (0..nd)
            .map(|k| {
                Pdf::Gaussian(Gaussian {
                    obs_idx: k,
                    mean: ParamRef::Const(means[k]),
                    sigma: ParamRef::Const(rf * (doms[k].1 - doms[k].0)),
                })
            })
            .collect(),
    ));
    let bkg = Pdf::Prod(ProdPdf::factorized(
        (0..nd).map(|k| Pdf::Exponential(Exponential { obs_idx: k, lambda: ParamRef::Const(doms[k].2) })).collect(),
    ));
    let names: Vec<String> = ["x", "y", "z"][..nd].iter().map(|s| s.to_string()).collect();
    m.add_channel(ParametricChannel::Unbinned {
        name: format!("ch{nd}d"),
        observables: names.clone(),
        domain: (0..nd).map(|k| (doms[k].0, doms[k].1)).collect(),
        components: vec![
            ParamComponent { name: "sig".into(), pdf: sig, yield_ref: ParamRef::from_expr_str("@0 * @1", vec![r, s]).unwrap(), is_signal: true },
            ParamComponent { name: "bkg".into(), pdf: bkg, yield_ref: ParamRef::Param(b), is_signal: false },
        ],
        data: UnbinnedDataset::from_columns(names, (0..nd).map(|k| vec![0.5 * (doms[k].0 + doms[k].1)]).collect()).unwrap(),
        masked: false,
        extended: true,
    })
    .unwrap();
    let t0 = Instant::now();
    let res = generate_asimov_parametric_at(&m, &m.nominal(0.0));
    let tg = t0.elapsed().as_secs_f64();
    match &res {
        Ok(am) => {
            let n = match &am.channels[0] { ParametricChannel::Unbinned { data, .. } => data.num_events(), _ => 0 };
            let p0 = am.nominal(0.0);
            let (_, g) = am.nll_and_grad(&p0);
            print!("ND nd={nd} res={rf} means={means:?} OK nodes={n} t_gen={tg:.2e}s eps={:+.3e}", g[r] / 100.0);
        }
        Err(e) => print!("ND nd={nd} res={rf} means={means:?} ERR t_gen={tg:.2e}s msg={e}"),
    }
    if do_lim {
        let t1 = Instant::now();
        let l = asymptotic_limits_parametric(&m, &LimitsOptions { blind: true, ..LimitsOptions::default() }, &combine_fit::quiet);
        let tl = t1.elapsed().as_secs_f64();
        match l {
            Ok(l) => print!(" median={:.8} t_lim={tl:.2e}s", l.expected[2]),
            Err(e) => print!(" LIMERR {e} t_lim={tl:.2e}s"),
        }
    }
    println!();
}
