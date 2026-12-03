//! External review repro for REV-NUM-07: time Model::nll_and_grad and fit on synthetic shape cards, and attribute
//! the template-morphing gradient cost with an in-example replica of model.rs:2041-2048 (O(M^2 B)) and an
//! O(M B) adjoint of the same quantity.
use std::cell::RefCell;
use std::time::Instant;

fn smooth(x: f64, r: f64) -> (f64, f64) {
    if x.abs() >= r {
        (x.signum(), 0.0)
    } else {
        let u = x / r;
        let u2 = u * u;
        (0.125 * u * (u2 * (3.0 * u2 - 10.0) + 15.0), 1.875 * (1.0 - u2).powi(2) / r)
    }
}

/// Copy of Template::shape (src/model.rs:418-457) for the Density, non-log case.
fn shape(t: &combine_fit::model::Template, p: &[f64], seed: Option<usize>) -> (Vec<f64>, Vec<f64>) {
    let n = t.h0.len();
    let mut h = vec![0.0; n];
    let mut dh = vec![0.0; n];
    for (k, m) in t.morphs.iter().enumerate() {
        let x = m.scale * p[m.param];
        let (s, ds) = smooth(x, m.region);
        for b in 0..n {
            h[b] += 0.5 * x * (m.diff[b] + s * m.sum[b]);
            if seed == Some(k) {
                dh[b] = m.scale * 0.5 * (m.diff[b] + s * m.sum[b] + x * ds * m.sum[b]);
            }
        }
    }
    for b in 0..n {
        h[b] += t.h0[b];
        if h[b] < 1e-9 {
            h[b] = 1e-9;
            dh[b] = 0.0;
        }
    }
    let (total, dtotal): (f64, f64) = (h.iter().sum(), dh.iter().sum());
    let f: Vec<f64> = h.iter().map(|v| v / total).collect();
    let df = (0..n).map(|b| (dh[b] - f[b] * dtotal) / total).collect();
    (f, df)
}

/// The library's loop: for each morph k, a full shape() pass. Returns sum_b w_b df_b per morph.
fn quadratic(t: &combine_fit::model::Template, p: &[f64], w: &[f64]) -> Vec<f64> {
    (0..t.morphs.len())
        .map(|k| {
            let (_, df) = shape(t, p, Some(k));
            df.iter().zip(w).map(|(a, b)| a * b).sum()
        })
        .collect()
}

/// One forward pass, one adjoint: O(M B).
fn linear(t: &combine_fit::model::Template, p: &[f64], w: &[f64]) -> Vec<f64> {
    let n = t.h0.len();
    let mut h = t.h0.clone();
    let mut sm = Vec::with_capacity(t.morphs.len());
    for m in &t.morphs {
        let x = m.scale * p[m.param];
        let (s, ds) = smooth(x, m.region);
        sm.push((x, s, ds));
        for b in 0..n {
            h[b] += 0.5 * x * (m.diff[b] + s * m.sum[b]);
        }
    }
    let cropped: Vec<bool> = h.iter().map(|&v| v < 1e-9).collect();
    for v in h.iter_mut() {
        if *v < 1e-9 {
            *v = 1e-9;
        }
    }
    let total: f64 = h.iter().sum();
    let wf: f64 = (0..n).map(|b| w[b] * h[b] / total).sum();
    let hbar: Vec<f64> = (0..n).map(|b| if cropped[b] { 0.0 } else { (w[b] - wf) / total }).collect();
    t.morphs
        .iter()
        .zip(&sm)
        .map(|(m, &(x, s, ds))| {
            let mut acc = 0.0;
            for b in 0..n {
                acc += hbar[b] * (m.diff[b] + s * m.sum[b] + x * ds * m.sum[b]);
            }
            m.scale * 0.5 * acc
        })
        .collect()
}

fn best<F: FnMut()>(reps: usize, inner: usize, mut f: F) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t0 = Instant::now();
        for _ in 0..inner {
            f();
        }
        best = best.min(t0.elapsed().as_secs_f64() / inner as f64);
    }
    best
}

fn main() {
    let path = std::env::args().nth(1).expect("card path");
    let do_fit = std::env::args().nth(2).map_or(true, |s| s != "nofit");
    let (_card, model) = combine_fit::load(&path, "125", &combine_fit::quiet).expect("load");
    let n = model.names.len();
    let mut p = model.initial.clone();
    for (i, v) in p.iter_mut().enumerate() {
        if model.names[i] != "r" {
            *v += 0.3 * ((i as f64) * 0.7).sin();
        }
    }
    let ops: usize = model.templates.iter().map(|t| t.morphs.len().pow(2) * t.h0.len()).sum();
    let ops_lin: usize = model.templates.iter().map(|t| t.morphs.len() * t.h0.len()).sum();
    // calibrate inner repeats to ~20 ms
    let one = best(1, 1, || { std::hint::black_box(model.nll_and_grad(&p)); });
    let inner = ((0.02 / one.max(1e-7)) as usize).clamp(1, 100000);
    let t_ng = best(7, inner, || { std::hint::black_box(model.nll_and_grad(&p)); });
    // replica of the morph-gradient loop
    let ws: Vec<Vec<f64>> = model.templates.iter().map(|t| (0..t.h0.len()).map(|b| ((b as f64) * 1.3).cos()).collect()).collect();
    let mut maxdiff: f64 = 0.0;
    for (t, w) in model.templates.iter().zip(&ws) {
        let (a, b) = (quadratic(t, &p, w), linear(t, &p, w));
        for (x, y) in a.iter().zip(&b) {
            maxdiff = maxdiff.max((x - y).abs() / x.abs().max(1e-300));
        }
    }
    let t_quad = best(7, inner, || {
        for (t, w) in model.templates.iter().zip(&ws) {
            std::hint::black_box(quadratic(t, &p, w));
        }
    });
    let t_lin = best(7, inner, || {
        for (t, w) in model.templates.iter().zip(&ws) {
            std::hint::black_box(linear(t, &p, w));
        }
    });
    println!(
        "card={path} nparams={n} templates={} morph_ops_M2B={ops} M_B={ops_lin} nll_and_grad_s={t_ng:.4e} replica_quad_s={t_quad:.4e} replica_lin_s={t_lin:.4e} quad_frac={:.3} adjoint_relerr={maxdiff:.1e} est_speedup_nll_and_grad={:.2}",
        model.templates.len(),
        t_quad / t_ng,
        t_ng / (t_ng - t_quad + t_lin)
    );
    if !do_fit {
        return;
    }
    let stamps: RefCell<Vec<(f64, String)>> = RefCell::new(Vec::new());
    let t0 = Instant::now();
    let log = |s: &str| stamps.borrow_mut().push((t0.elapsed().as_secs_f64(), s.to_string()));
    let mut fit_best = f64::INFINITY;
    let mut last = None;
    for _ in 0..5 {
        stamps.borrow_mut().clear();
        let ta = Instant::now();
        let res = combine_fit::fit(&model, &[], None, &log).expect("fit");
        let total = ta.elapsed().as_secs_f64();
        if total < fit_best {
            fit_best = total;
            last = Some((res, stamps.borrow().clone(), ta.duration_since(t0).as_secs_f64()));
        }
    }
    let (res, st, off) = last.unwrap();
    println!("fit_s={fit_best:.4e} fit/nll_and_grad={:.0} converged={} message={:?}", fit_best / t_ng, res.converged, res.message);
    let mut prev = off;
    for (t, s) in &st {
        println!("  +{:.4e}s  {}", t - prev, s);
        prev = *t;
    }
    println!("  +{:.4e}s  (after last log line: final gradient, eigen x2, inverse, warnings)", off + fit_best - prev);
}
