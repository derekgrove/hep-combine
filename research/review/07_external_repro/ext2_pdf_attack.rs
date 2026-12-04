//! T4 (pdf) Round 2: try to get a wrong expected limit past the b58cd41 Asimov closure check.
//! 1D Gaussian signal on an exponential background on [100, 1000], blind AsymptoticLimits via the library.
//! usage: pdf_attack <mode> <sigma> <mean> <beff> [arg]
//!   mode = fixed | mhfree (arg = half-range) | mhcon (arg = constraint width) | lamfree | resnuis (arg = rel. width)
use combine_fit::parametric::{
    asymptotic_limits_parametric, generate_asimov_parametric_at, ParamComponent, ParametricChannel,
    ParametricModel, UnbinnedDataset,
};
use combine_fit::pdfs::{Exponential, Gaussian, ParamRef, Pdf};
use combine_fit::stats::LimitsOptions;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mode = a[1].as_str();
    let sigma: f64 = a[2].parse().unwrap();
    let mean: f64 = a[3].parse().unwrap();
    let beff: f64 = a[4].parse().unwrap();
    let arg: f64 = a.get(5).map(|v| v.parse().unwrap()).unwrap_or(0.0);
    let ev = |k: &str, d: f64| std::env::var(k).ok().map(|v| v.parse::<f64>().unwrap()).unwrap_or(d);
    let (lo, hi, lam0) = (ev("LO", 100.0), ev("HI", 1000.0), ev("LAM", -0.004));
    let (mhlo, mhhi) = (ev("MHLO", mean - arg), ev("MHHI", mean + arg));
    let pb = lam0.abs() * (lam0 * mean).exp() / ((lam0 * lo).exp() - (lam0 * hi).exp());
    let nb = beff / (2.0 * std::f64::consts::PI.sqrt() * sigma * pb);
    let s = beff.sqrt();
    let mut m = ParametricModel::new();
    let r = m.add_poi("r", 1.0, (0.0, 1e9)).unwrap();
    let si = m.add_constant_param("S", s).unwrap();
    let bi = m.add_constant_param("NB", nb).unwrap();
    let mh = match mode {
        "mhfree" => m.add_param("MH", mean, (mhlo, mhhi)).unwrap(),
        "mhcon" => {
            let k = m.add_param("MH", mean, (mean - 10.0 * arg, mean + 10.0 * arg)).unwrap();
            m.add_gaussian_constraint(k, mean, arg).unwrap();
            k
        }
        _ => m.add_constant_param("MH", mean).unwrap(),
    };
    let lam = if mode == "lamfree" {
        m.add_param("lam", lam0, (-0.02, 0.0)).unwrap()
    } else {
        m.add_constant_param("lam", lam0).unwrap()
    };
    let sig_ref = if mode == "resnuis" {
        let th = m.add_param("theta", 0.0, (-5.0, 5.0)).unwrap();
        m.add_gaussian_constraint(th, 0.0, 1.0).unwrap();
        ParamRef::from_expr_str(&format!("{sigma:e} * (1 + {arg:e} * @0)"), vec![th]).unwrap()
    } else {
        ParamRef::Const(sigma)
    };
    m.add_channel(ParametricChannel::Unbinned {
        name: "ch".into(),
        observables: vec!["x".into()],
        domain: vec![(lo, hi)],
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: Pdf::Gaussian(Gaussian { obs_idx: 0, mean: ParamRef::Param(mh), sigma: sig_ref }),
                yield_ref: ParamRef::from_expr_str("@0 * @1", vec![r, si]).unwrap(),
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: Pdf::Exponential(Exponential { obs_idx: 0, lambda: ParamRef::Param(lam) }),
                yield_ref: ParamRef::Param(bi),
                is_signal: false,
            },
        ],
        data: UnbinnedDataset::from_1d("x", vec![500.0]).unwrap(),
        masked: false,
        extended: true,
    })
    .unwrap();
    let t0 = Instant::now();
    let asi = generate_asimov_parametric_at(&m, &m.nominal(0.0));
    let tgen = t0.elapsed().as_secs_f64();
    let nodes = asi.as_ref().map(|am| match &am.channels[0] {
        ParametricChannel::Unbinned { data, .. } => data.num_events(),
        _ => 0,
    });
    if let Ok(am) = asi.as_ref() {
        if let ParametricChannel::Unbinned { data, .. } = &am.channels[0] {
            let mut xs: Vec<f64> = data.column_slices()[0].to_vec();
            xs.sort_by(|a, b| a.total_cmp(b));
            let mut mx = 0.0_f64; let mut at = 0.0;
            for w in xs.windows(2) { if w[0] >= mhlo && w[1] <= mhhi && w[1] - w[0] > mx { mx = w[1] - w[0]; at = w[0]; } }
            let near: Vec<f64> = xs.windows(2).filter(|w| (w[0] - mean).abs() < sigma).map(|w| w[1] - w[0]).collect();
            println!("MESH nodes={} max_spacing_in_MH_range={mx:.4} at x={at:.3} (sigma={sigma}) max_spacing_within_1sigma_of_nominal={:.4}", xs.len(), near.iter().cloned().fold(0.0, f64::max));
        }
    }
    if std::env::var("SCAN").is_ok() {
        // profile mechanism: NLL(r, MH) - NLL(0, MH0) on the r = 0 Asimov dataset, MH scanned
        let am = asi.as_ref().unwrap();
        let p0 = am.nominal(0.0);
        let n0 = am.nll(&p0);
        let rr: f64 = std::env::var("SCAN").unwrap().parse().unwrap();
        let mut best = (f64::INFINITY, 0.0);
        let mut k = 0;
        while k <= 20000 {
            let mhv = mhlo + (mhhi - mhlo) * k as f64 / 20000.0;
            let mut p = p0.clone();
            p[r] = rr;
            p[mh] = mhv;
            let d = 2.0 * (am.nll(&p) - n0);
            if d < best.0 { best = (d, mhv); }
            if k % 1000 == 0 { println!("SCAN r={rr} MH={mhv:.4} 2dNLL={d:.6}"); }
            k += 1;
        }
        println!("SCAN r={rr} min 2dNLL={:.6} at MH={:.5}", best.0, best.1);
        let mut p = p0.clone(); p[r] = rr;
        println!("SCAN r={rr} at nominal MH 2dNLL={:.6}", 2.0 * (am.nll(&p) - n0));
        return;
    }
    let t1 = Instant::now();
    let lim = asymptotic_limits_parametric(&m, &LimitsOptions { blind: true, ..LimitsOptions::default() }, &combine_fit::quiet);
    let tlim = t1.elapsed().as_secs_f64();
    match lim {
        Ok(l) => println!(
            "ATTACK mode={mode} sigma={sigma} mean={mean} beff={beff:e} arg={arg} S={s:.10e} NB={nb:.10e} nodes={nodes:?} t_gen={tgen:.2e}s t_lim={tlim:.2e}s exp=[{:.6},{:.6},{:.8},{:.6},{:.6}]",
            l.expected[0], l.expected[1], l.expected[2], l.expected[3], l.expected[4]
        ),
        Err(e) => println!("ATTACK mode={mode} sigma={sigma} mean={mean} beff={beff:e} arg={arg} nodes={nodes:?} ERR {e}"),
    }
}
