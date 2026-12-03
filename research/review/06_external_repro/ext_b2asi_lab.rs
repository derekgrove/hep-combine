//! External review experiment (reviewer key b2asi): accuracy of the continuous Asimov dataset built by
//! `combine_fit::parametric::generate_asimov_parametric_at` (src/parametric.rs:2576-2760), and of a
//! proposed replacement quadrature implemented HERE (not in the library).
//!
//! Uses only the public API, plus a verbatim copy of the private `composite_gl8_nodes` and `GL8_HALF`
//! (src/parametric.rs:2534-2565, :37-42) to reproduce library nodes with all events (step 5).
//!
//! Definitions used throughout:
//!   S      = signal yield at r = 1 (analytic, = yield parameter).
//!   eps    = (S - S_quad)/S = dNLL/dr at r = 0 on the r = 0 Asimov dataset, divided by S
//!            (positive = signal deficit in the Asimov dataset).
//!   B_eff  = S^2 / int s(x)^2 / b(x) dx   (reference quadrature), Z = S / sqrt(B_eff).
//!   Expected limit: CLs asymptotic, b-only Asimov, r_hat clamped to >= 0, q_A(r) = (Phi^-1(p)+Phi^-1(1-0.05p))^2,
//!   no nuisance parameters (fixed background) so q_A needs no profiling: 1D root finding on the model NLL.
//!
//! Usage: ext_b2asi_lab <mode> [args]
//!   eps1d  <kind> <sigma> <npos> <beffs comma>   position sweep over base panel 14 of [100,1000]
//!   twod   <sx> <sy> <npos>                      2D product of Gaussians
//!   threed <npos>                                3D product of Gaussians (eps only)
//!   binned                                       BinnedParametric Asimov counts dump (step 4)
//!   cond   <N> <nseeds>                          conditional observable (step 5)
//!   checklib                                     own limit solver vs library driver
#![allow(clippy::too_many_arguments, clippy::needless_range_loop, clippy::excessive_precision)]

use std::time::Instant;

use combine_fit::parametric::{
    asymptotic_limits_parametric, generate_asimov_parametric_at, BinnedParametricData, ChannelData,
    ParamComponent, ParametricChannel, ParametricModel, UnbinnedDataset,
};
use combine_fit::pdfs::{
    AddMode, AddPdf, BreitWigner, CrystalBall, DoubleCrystalBall, Exponential, Gaussian, GenericArg,
    GenericPdf, ParamRef, Pdf, ProdPdf, Voigtian,
};
use combine_fit::stats::LimitsOptions;

// ---- verbatim copy of src/parametric.rs:37-42 ----
const GL8_HALF: [(f64, f64); 4] = [
    (0.183_434_642_495_649_80, 0.362_683_783_378_361_98),
    (0.525_532_409_916_328_99, 0.313_706_645_877_887_29),
    (0.796_666_477_413_626_74, 0.222_381_034_453_374_47),
    (0.960_289_856_497_536_23, 0.101_228_536_290_376_26),
];
// ---- verbatim copy of src/parametric.rs:2534-2565 ----
fn composite_gl8_nodes(lo: f64, hi: f64, n_base_panels: usize, hints: &[f64]) -> Vec<(f64, f64)> {
    let n_base = n_base_panels.max(1);
    let mut edges = Vec::with_capacity(n_base + 1 + hints.len());
    for i in 0..=n_base {
        edges.push(lo + (hi - lo) * (i as f64 / n_base as f64));
    }
    for &h in hints {
        if h.is_finite() && h > lo && h < hi {
            edges.push(h);
        }
    }
    edges.sort_by(f64::total_cmp);
    edges.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * (1.0 + b.abs()));
    let mut nodes = Vec::with_capacity(edges.len().saturating_sub(1) * 8);
    for w in edges.windows(2) {
        let a = w[0];
        let b = w[1];
        let mid = 0.5 * (a + b);
        let half = 0.5 * (b - a);
        if half <= 0.0 {
            continue;
        }
        for &(xi, wi) in GL8_HALF.iter().rev() {
            nodes.push((mid - half * xi, half * wi));
        }
        for &(xi, wi) in &GL8_HALF {
            nodes.push((mid + half * xi, half * wi));
        }
    }
    nodes
}

fn gl8_panel(a: f64, b: f64, out: &mut Vec<(f64, f64)>) {
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    for &(xi, wi) in GL8_HALF.iter().rev() {
        out.push((mid - half * xi, half * wi));
    }
    for &(xi, wi) in &GL8_HALF {
        out.push((mid + half * xi, half * wi));
    }
}

// =================================================================================================
// Proposed replacement (example-only implementation)
// =================================================================================================

/// Leaf hints, as in src/pdfs/mod.rs:787-801 (BreitWigner re-typed from :795-799).
fn leaf_hints(pdf: &Pdf, params: &[f64]) -> Vec<f64> {
    match pdf {
        Pdf::Gaussian(p) => p.hints(&[], params),
        Pdf::CrystalBall(p) => p.hints(&[], params),
        Pdf::DoubleCrystalBall(p) => p.hints(&[], params),
        Pdf::Voigtian(p) => p.hints(&[], params),
        Pdf::Landau(p) => p.hints(&[], params),
        Pdf::Argus(p) => p.hints(&[], params),
        Pdf::BreitWigner(p) => {
            let mu = p.mean.eval_at(&[], params);
            let w = p.width.eval_at(&[], params).abs();
            vec![mu - 4.0 * w, mu - w, mu, mu + w, mu + 4.0 * w]
        }
        _ => Vec::new(),
    }
}

#[derive(Clone, Debug)]
struct Feat {
    c: f64,
    s: f64,
    pts: Vec<f64>,
}

/// Recursive feature collection through Add / Prod on axis `axis`.
fn collect_feats(pdf: &Pdf, params: &[f64], axis: usize, out: &mut Vec<Feat>) {
    match pdf {
        Pdf::Add(a) => {
            for p in &a.pdfs {
                collect_feats(p, params, axis, out);
            }
        }
        Pdf::Prod(p) => {
            for f in &p.factors {
                collect_feats(&f.pdf, params, axis, out);
            }
        }
        leaf => {
            let obs = leaf.observables();
            if obs.len() == 1 && obs[0] == axis {
                let mut h: Vec<f64> = leaf_hints(leaf, params).into_iter().filter(|v| v.is_finite()).collect();
                if h.is_empty() {
                    return;
                }
                h.sort_by(f64::total_cmp);
                let c = h[h.len() / 2];
                let mut s = f64::INFINITY;
                for w in h.windows(2) {
                    let g = w[1] - w[0];
                    if g > 0.0 {
                        s = s.min(g);
                    }
                }
                if !s.is_finite() {
                    s = 1e-3 * c.abs().max(1.0);
                }
                out.push(Feat { c, s, pts: h });
            }
        }
    }
}

/// Graded mesh: uniform `n_uni` panels united with, around each feature, panels of width s/2 out to
/// +-12 s, then widths growing by 1.4 until they reach the uniform width; plus every hint point.
fn graded_edges(lo: f64, hi: f64, n_uni: usize, feats: &[Feat]) -> Vec<f64> {
    let mut e = Vec::new();
    for i in 0..=n_uni {
        e.push(lo + (hi - lo) * i as f64 / n_uni as f64);
    }
    let base_w = (hi - lo) / n_uni as f64;
    let mut smin = base_w;
    for f in feats {
        smin = smin.min(f.s);
        let w0 = 0.5 * f.s;
        for k in -24i64..=24 {
            e.push(f.c + k as f64 * w0);
        }
        for dir in [-1.0, 1.0] {
            let mut x = f.c + dir * 12.0 * f.s;
            let mut w = w0;
            while w < base_w {
                w *= 1.4;
                x += dir * w;
                if x <= lo || x >= hi {
                    break;
                }
                e.push(x);
            }
        }
        e.extend(f.pts.iter().copied());
    }
    e.retain(|x| x.is_finite() && *x >= lo && *x <= hi);
    e.sort_by(f64::total_cmp);
    let tol = 1e-6 * smin;
    let mut out: Vec<f64> = Vec::with_capacity(e.len());
    for x in e {
        match out.last() {
            Some(&l) if x - l < tol => {
                if x == hi {
                    *out.last_mut().unwrap() = hi;
                }
            }
            _ => out.push(x),
        }
    }
    out
}

fn gl8_int(f: &mut dyn FnMut(f64) -> f64, a: f64, b: f64) -> f64 {
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let mut s = 0.0;
    for &(xi, wi) in &GL8_HALF {
        s += wi * (f(mid - half * xi) + f(mid + half * xi));
    }
    s * half
}

/// Adaptive bisection: split a panel while GL8(panel) and GL8(left)+GL8(right) differ by more than
/// tol (absolute, the densities are normalised so the component total is 1) for ANY density.
fn adapt_edges(edges: &[f64], dens: &mut [Box<dyn FnMut(f64) -> f64 + '_>], tol: f64, max_depth: usize) -> Vec<f64> {
    let mut out = vec![edges[0]];
    for w in edges.windows(2) {
        let mut stack = vec![(w[0], w[1], 0usize)];
        let mut accepted: Vec<(f64, f64)> = Vec::new();
        while let Some((a, b, d)) = stack.pop() {
            let m = 0.5 * (a + b);
            let mut split = false;
            if d < max_depth {
                for f in dens.iter_mut() {
                    let i1 = gl8_int(f.as_mut(), a, b);
                    let i2 = gl8_int(f.as_mut(), a, m) + gl8_int(f.as_mut(), m, b);
                    if (i1 - i2).abs() > tol {
                        split = true;
                        break;
                    }
                }
            }
            if split {
                stack.push((m, b, d + 1));
                stack.push((a, m, d + 1));
            } else {
                accepted.push((a, b));
            }
        }
        for (_, b) in accepted {
            out.push(b);
        }
    }
    out
}

fn nodes_from_edges(edges: &[f64]) -> Vec<(f64, f64)> {
    let mut n = Vec::with_capacity(edges.len() * 8);
    for w in edges.windows(2) {
        if w[1] > w[0] {
            gl8_panel(w[0], w[1], &mut n);
        }
    }
    n
}

/// Per-axis proposed nodes for an unbinned channel. `n_uni` uniform panels, `tol` bisection tolerance.
/// Densities driving the bisection: on a 1D channel each component's normalised pdf; on a kD channel each
/// 1D leaf found (recursively) on that axis, normalised over that axis.
fn proposed_axis_nodes(model: &ParametricModel, params: &[f64], axis: usize, n_uni: usize, tol: f64, adapt: bool) -> Vec<(f64, f64)> {
    let ParametricChannel::Unbinned { domain, components, .. } = &model.channels[0] else { panic!() };
    let (lo, hi) = domain[axis];
    let mut feats = Vec::new();
    for c in components {
        collect_feats(&c.pdf, params, axis, &mut feats);
    }
    let edges = graded_edges(lo, hi, n_uni, &feats);
    if !adapt {
        return nodes_from_edges(&edges);
    }
    let nd = domain.len();
    let mut leaves: Vec<Pdf> = Vec::new();
    fn leaves_on(p: &Pdf, axis: usize, out: &mut Vec<Pdf>) {
        match p {
            Pdf::Add(a) => a.pdfs.iter().for_each(|q| leaves_on(q, axis, out)),
            Pdf::Prod(pp) => pp.factors.iter().for_each(|f| leaves_on(&f.pdf, axis, out)),
            leaf => {
                let o = leaf.observables();
                if o.len() == 1 && o[0] == axis {
                    out.push(leaf.clone());
                }
            }
        }
    }
    if nd == 1 {
        for c in components {
            leaves.push(c.pdf.clone());
        }
    } else {
        for c in components {
            leaves_on(&c.pdf, axis, &mut leaves);
        }
    }
    let dom = domain.clone();
    let mut dens: Vec<Box<dyn FnMut(f64) -> f64 + '_>> = Vec::new();
    for l in leaves {
        let dom = dom.clone();
        let mut xb = vec![0.0; nd];
        dens.push(Box::new(move |x: f64| {
            xb[axis] = x;
            l.eval_norm(&xb, &dom, params).unwrap_or(0.0)
        }));
    }
    let e2 = adapt_edges(&edges, &mut dens, tol, 40);
    nodes_from_edges(&e2)
}

/// Closure check: sum_i w_i p_c(x_i) - 1 per component (tensor product over axes).
fn closure(model: &ParametricModel, params: &[f64], dim_nodes: &[Vec<(f64, f64)>]) -> Vec<f64> {
    let ParametricChannel::Unbinned { domain, components, .. } = &model.channels[0] else { panic!() };
    let nd = dim_nodes.len();
    let mut res = Vec::new();
    for c in components {
        let mut idx = vec![0usize; nd];
        let mut x = vec![0.0; nd];
        let mut s = 0.0;
        loop {
            let mut w = 1.0;
            for d in 0..nd {
                x[d] = dim_nodes[d][idx[d]].0;
                w *= dim_nodes[d][idx[d]].1;
            }
            s += w * c.pdf.eval_norm(&x, domain, params).unwrap();
            let mut carry = true;
            for d in (0..nd).rev() {
                idx[d] += 1;
                if idx[d] < dim_nodes[d].len() {
                    carry = false;
                    break;
                }
                idx[d] = 0;
            }
            if carry {
                break;
            }
        }
        res.push(s - 1.0);
    }
    res
}

/// Asimov model from explicit per-axis nodes (full domain integration, as src/parametric.rs:2656-2694).
fn asimov_from_nodes(model: &ParametricModel, params: &[f64], dim_nodes: &[Vec<(f64, f64)>]) -> ParametricModel {
    let ParametricChannel::Unbinned { domain, components, observables, .. } = &model.channels[0] else { panic!() };
    let nd = dim_nodes.len();
    let mut cols = vec![Vec::new(); nd];
    let mut ws = Vec::new();
    let mut idx = vec![0usize; nd];
    let mut x = vec![0.0; nd];
    let ys: Vec<f64> = components.iter().map(|c| c.yield_ref.eval(params)).collect();
    loop {
        let mut w = 1.0;
        for d in 0..nd {
            x[d] = dim_nodes[d][idx[d]].0;
            w *= dim_nodes[d][idx[d]].1;
        }
        let mut dens = 0.0;
        for (c, comp) in components.iter().enumerate() {
            if ys[c] != 0.0 {
                dens += ys[c] * comp.pdf.eval_norm(&x, domain, params).unwrap();
            }
        }
        let wt = w * dens;
        if wt.is_finite() && wt > 0.0 {
            for d in 0..nd {
                cols[d].push(x[d]);
            }
            ws.push(wt);
        }
        let mut carry = true;
        for d in (0..nd).rev() {
            idx[d] += 1;
            if idx[d] < dim_nodes[d].len() {
                carry = false;
                break;
            }
            idx[d] = 0;
        }
        if carry {
            break;
        }
    }
    let ds = UnbinnedDataset::from_columns(observables.clone(), cols).unwrap().with_weights(ws).unwrap();
    model.with_fixed_channel_data(0, ChannelData::Unbinned(ds)).unwrap()
}

fn n_events(m: &ParametricModel) -> usize {
    match &m.channels[0] {
        ParametricChannel::Unbinned { data, .. } => data.num_events(),
        _ => 0,
    }
}

// =================================================================================================
// Own expected-limit solver (no nuisances): q_A(r) = 2 (NLL(r) - NLL(r_hat)), r_hat >= 0
// =================================================================================================
fn norm_ppf(p: f64) -> f64 {
    combine_fit::stats::norm_ppf(p)
}
fn targets() -> [f64; 5] {
    let mut t = [0.0; 5];
    for (i, p) in [0.025, 0.16, 0.5, 0.84, 0.975].iter().enumerate() {
        let s = norm_ppf(*p) + norm_ppf(1.0 - 0.05 * p);
        t[i] = s * s;
    }
    t
}

fn exp_limits(am: &ParametricModel, r_idx: usize) -> ([f64; 5], f64) {
    let mut p = am.nominal(0.0);
    let mut nll = |r: f64| {
        p[r_idx] = r;
        am.nll_and_grad(&p)
    };
    // r_hat >= 0 via bisection on the derivative
    let (_, g0) = nll(0.0);
    let mut rhat = 0.0;
    let nll_rhat;
    if g0[r_idx] < 0.0 {
        let mut a = 0.0;
        let mut b = 1e-3;
        while nll(b).1[r_idx] < 0.0 {
            a = b;
            b *= 2.0;
        }
        for _ in 0..200 {
            let m = 0.5 * (a + b);
            if nll(m).1[r_idx] < 0.0 {
                a = m;
            } else {
                b = m;
            }
            if b - a < 1e-15 * b {
                break;
            }
        }
        rhat = 0.5 * (a + b);
    }
    nll_rhat = nll(rhat).0;
    let mut out = [f64::NAN; 5];
    for (i, t) in targets().iter().enumerate() {
        let mut a = rhat;
        let mut b = rhat.max(1e-3) * 2.0;
        while 2.0 * (nll(b).0 - nll_rhat) < *t {
            a = b;
            b *= 2.0;
        }
        for _ in 0..200 {
            let m = 0.5 * (a + b);
            if 2.0 * (nll(m).0 - nll_rhat) < *t {
                a = m;
            } else {
                b = m;
            }
            if b - a < 1e-13 * b {
                break;
            }
        }
        out[i] = 0.5 * (a + b);
    }
    (out, rhat)
}

// =================================================================================================
// Models
// =================================================================================================
const LO: f64 = 100.0;
const HI: f64 = 1000.0;
const LAM: f64 = -0.004;

fn sig_pdf(kind: &str, mean: f64, sigma: f64) -> Pdf {
    let g = |m: f64, s: f64| Pdf::Gaussian(Gaussian { obs_idx: 0, mean: ParamRef::Const(m), sigma: ParamRef::Const(s) });
    match kind {
        "gauss" => g(mean, sigma),
        "add1g" => Pdf::Add(AddPdf { pdfs: vec![g(mean, sigma)], coeffs: vec![], mode: AddMode::Fractions { recursive: false } }),
        // RooAddPdf-like double Gaussian: 0.7 G(sigma) + 0.3 G(3 sigma)
        "add2g" => Pdf::Add(AddPdf {
            pdfs: vec![g(mean, sigma), g(mean, 3.0 * sigma)],
            coeffs: vec![ParamRef::Const(0.7)],
            mode: AddMode::Fractions { recursive: false },
        }),
        "generic" => Pdf::Generic(
            GenericPdf::from_str(
                "exp(-0.5*((@0-@1)/@2)*((@0-@1)/@2))",
                vec![GenericArg::Obs(0), GenericArg::Param(ParamRef::Const(mean)), GenericArg::Param(ParamRef::Const(sigma))],
            )
            .unwrap(),
        ),
        "cb" => Pdf::CrystalBall(CrystalBall { obs_idx: 0, mean: ParamRef::Const(mean), sigma: ParamRef::Const(sigma), alpha: ParamRef::Const(1.2), n: ParamRef::Const(3.0) }),
        "dcb" => Pdf::DoubleCrystalBall(DoubleCrystalBall {
            obs_idx: 0,
            mean: ParamRef::Const(mean),
            sigma: ParamRef::Const(sigma),
            alpha_l: ParamRef::Const(1.5),
            n_l: ParamRef::Const(4.0),
            alpha_r: ParamRef::Const(2.0),
            n_r: ParamRef::Const(6.0),
        }),
        // Voigtian with Lorentzian FWHM = sigma
        "voigt" => Pdf::Voigtian(Voigtian { obs_idx: 0, mean: ParamRef::Const(mean), width: ParamRef::Const(sigma), sigma: ParamRef::Const(sigma) }),
        // Breit-Wigner with FWHM = sigma
        "bw" => Pdf::BreitWigner(BreitWigner { obs_idx: 0, mean: ParamRef::Const(mean), width: ParamRef::Const(sigma) }),
        k => panic!("unknown kind {k}"),
    }
}

/// 1D model: r * S * sig + NB * exp(LAM x) on [LO, HI], nothing floats except r.
fn build1d(kind: &str, mean: f64, sigma: f64, s: f64, nb: f64) -> ParametricModel {
    let mut m = ParametricModel::new();
    let r = m.add_poi("r", 1.0, (0.0, 1e9)).unwrap();
    let s1 = m.add_constant_param("S", s).unwrap();
    let b1 = m.add_constant_param("NB", nb).unwrap();
    m.add_channel(ParametricChannel::Unbinned {
        name: "ch".into(),
        observables: vec!["m".into()],
        domain: vec![(LO, HI)],
        components: vec![
            ParamComponent { name: "sig".into(), pdf: sig_pdf(kind, mean, sigma), yield_ref: ParamRef::from_expr_str("@0 * @1", vec![r, s1]).unwrap(), is_signal: true },
            ParamComponent { name: "bkg".into(), pdf: Pdf::Exponential(Exponential { obs_idx: 0, lambda: ParamRef::Const(LAM) }), yield_ref: ParamRef::Param(b1), is_signal: false },
        ],
        data: UnbinnedDataset::from_1d("m", vec![550.0]).unwrap(),
        masked: false,
        extended: true,
    })
    .unwrap();
    m
}

/// eps of an Asimov model generated at r = 0: dNLL/dr / S.
fn eps_of(am: &ParametricModel, s: f64) -> f64 {
    let p = am.nominal(0.0);
    am.nll_and_grad(&p).1[0] / s
}

/// int s^2/b over the given Asimov nodes (as weights at r = 0, i.e. alpha_i = w_i / b(x_i)).
fn i2_of(model: &ParametricModel, nodes: &[Vec<(f64, f64)>]) -> f64 {
    let ParametricChannel::Unbinned { domain, components, .. } = &model.channels[0] else { panic!() };
    let p = model.nominal(1.0);
    let nd = nodes.len();
    let mut idx = vec![0usize; nd];
    let mut x = vec![0.0; nd];
    let mut tot = 0.0;
    loop {
        let mut w = 1.0;
        for d in 0..nd {
            x[d] = nodes[d][idx[d]].0;
            w *= nodes[d][idx[d]].1;
        }
        let s = components[0].yield_ref.eval(&p) * components[0].pdf.eval_norm(&x, domain, &p).unwrap();
        let b = components[1].yield_ref.eval(&p) * components[1].pdf.eval_norm(&x, domain, &p).unwrap();
        if b > 0.0 {
            tot += w * s * s / b;
        }
        let mut carry = true;
        for d in (0..nd).rev() {
            idx[d] += 1;
            if idx[d] < nodes[d].len() {
                carry = false;
                break;
            }
            idx[d] = 0;
        }
        if carry {
            break;
        }
    }
    tot
}

fn rel(a: f64, b: f64) -> f64 {
    a / b - 1.0
}

/// Reference nodes: proposed mesh at 4x density everywhere (scale/8 panels, 128 uniform), tol 1e-13.
fn ref_nodes(model: &ParametricModel, p: &[f64], axis: usize, n_uni: usize) -> Vec<(f64, f64)> {
    // refine proposed mesh by splitting every panel into 4
    let base = proposed_axis_nodes(model, p, axis, n_uni, 1e-13, true);
    let mut edges = Vec::new();
    for ch in base.chunks(8) {
        // recover panel edges from GL8 extremal nodes
        let mid = 0.5 * (ch[0].0 + ch[7].0);
        let half = 0.5 * (ch[7].0 - ch[0].0) / GL8_HALF[3].0;
        edges.push((mid - half, mid + half));
    }
    let mut out = Vec::new();
    for (a, b) in edges {
        for k in 0..4 {
            let a2 = a + (b - a) * k as f64 / 4.0;
            let b2 = a + (b - a) * (k + 1) as f64 / 4.0;
            gl8_panel(a2, b2, &mut out);
        }
    }
    out
}

fn cmd_eps1d(args: &[String]) {
    let kind = args[0].as_str();
    let sigma: f64 = args[1].parse().unwrap();
    let npos: usize = args[2].parse().unwrap();
    let beffs: Vec<f64> = args.get(3).map(|s| s.split(',').filter(|v| !v.is_empty()).map(|v| v.parse().unwrap()).collect()).unwrap_or_default();
    let h = (HI - LO) / 32.0;
    // (f, mean, eps_def, eps_prop, eps_prop_noadapt, eps_ref, n_def, n_prop, t_def, t_prop, clos)
    let mut rows = Vec::new();
    for j in 0..npos {
        let f = (j as f64 + 0.5) / npos as f64;
        let mean = LO + (14.0 + f) * h;
        let m = build1d(kind, mean, sigma, 1.0, 1e4);
        let p0 = m.nominal(0.0);
        let t = Instant::now();
        let a_def = generate_asimov_parametric_at(&m, &p0).unwrap();
        let t_def = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let nodes_p = proposed_axis_nodes(&m, &p0, 0, 32, 1e-10, true);
        let a_prop = asimov_from_nodes(&m, &p0, std::slice::from_ref(&nodes_p));
        let t_prop = t.elapsed().as_secs_f64();
        let nodes_g = proposed_axis_nodes(&m, &p0, 0, 32, 1e-10, false);
        let a_g = asimov_from_nodes(&m, &p0, std::slice::from_ref(&nodes_g));
        let nodes_r = ref_nodes(&m, &p0, 0, 128);
        let a_r = asimov_from_nodes(&m, &p0, std::slice::from_ref(&nodes_r));
        let clos = closure(&m, &p0, std::slice::from_ref(&nodes_p));
        let clos_r = closure(&m, &p0, std::slice::from_ref(&nodes_r));
        let row = (f, mean, eps_of(&a_def, 1.0), eps_of(&a_prop, 1.0), eps_of(&a_g, 1.0), eps_of(&a_r, 1.0), n_events(&a_def), n_events(&a_prop), t_def, t_prop, clos.clone(), clos_r.clone(), n_events(&a_g));
        println!(
            "POS kind={kind} sigma={sigma} f={f:.4} mean={mean:.5} eps_def={:+.4e} eps_prop={:+.3e} eps_graded_only={:+.3e} eps_ref={:+.2e} nodes def={} prop={} graded_only={} ref={} t_def={:.2e}s t_prop={:.2e}s closure_prop=[{:+.1e},{:+.1e}] closure_ref=[{:+.1e},{:+.1e}]",
            row.2, row.3, row.4, row.5, row.6, row.7, row.12, nodes_r.len(), t_def, t_prop, clos[0], clos[1], clos_r[0], clos_r[1]
        );
        rows.push(row);
    }
    let worst_def = rows.iter().cloned().fold(rows[0].clone(), |a, b| if b.2.abs() > a.2.abs() { b } else { a });
    let mx = rows.iter().map(|r| r.2).fold(f64::NEG_INFINITY, f64::max);
    let mn = rows.iter().map(|r| r.2).fold(f64::INFINITY, f64::min);
    let wp = rows.iter().map(|r| r.3.abs()).fold(0.0, f64::max);
    let wg = rows.iter().map(|r| r.4.abs()).fold(0.0, f64::max);
    let wc = rows.iter().map(|r| r.10[0].abs().max(r.10[1].abs())).fold(0.0, f64::max);
    let np = rows.iter().map(|r| r.7).max().unwrap();
    let tp = rows.iter().map(|r| r.9).fold(0.0, f64::max);
    let td = rows.iter().map(|r| r.8).fold(0.0, f64::max);
    println!(
        "SUMMARY kind={kind} sigma={sigma} npos={npos} eps_def[min,max]=[{mn:+.4e},{mx:+.4e}] worst_at_f={:.4} | max|eps| prop={wp:.2e} graded_only={wg:.2e} | max|closure| prop={wc:.1e} | nodes def={} prop<={np} | t def<={td:.1e}s prop<={tp:.1e}s",
        worst_def.0, worst_def.6
    );
    // limits at worst position (and at the position of max signal excess, if different sign)
    let mut picks = vec![worst_def.clone()];
    let other = rows.iter().cloned().fold(rows[0].clone(), |a, b| if b.2 * worst_def.2 < 0.0 && b.2.abs() > a.2.abs() * (if a.2 * worst_def.2 < 0.0 { 1.0 } else { 0.0 }) { b } else { a });
    if other.2 * worst_def.2 < 0.0 {
        picks.push(other);
    }
    for pk in picks {
        let mean = pk.1;
        for &be in &beffs {
            // nb so that B_eff = be with S = 1: B_eff = S^2 / I2, I2 proportional to 1/nb
            let m1 = build1d(kind, mean, sigma, 1.0, 1.0);
            let p1 = m1.nominal(0.0);
            let rn = ref_nodes(&m1, &p1, 0, 128);
            let i2 = i2_of(&m1, std::slice::from_ref(&rn)); // = nb_ref... with S=1, NB=1
            let nb = be * i2; // B_eff(nb) = 1/(i2/nb) = nb/i2
            let s = be.sqrt(); // Z = 1
            let m = build1d(kind, mean, sigma, s, nb);
            let p0 = m.nominal(0.0);
            let t = Instant::now();
            let lib = asymptotic_limits_parametric(&m, &LimitsOptions { blind: true, ..LimitsOptions::default() }, &combine_fit::quiet).unwrap().expected;
            let t_lib = t.elapsed().as_secs_f64();
            let a_def = generate_asimov_parametric_at(&m, &p0).unwrap();
            let (l_def, rhat_def) = exp_limits(&a_def, 0);
            let np = proposed_axis_nodes(&m, &p0, 0, 32, 1e-10, true);
            let (l_prop, _) = exp_limits(&asimov_from_nodes(&m, &p0, std::slice::from_ref(&np)), 0);
            let rn = ref_nodes(&m, &p0, 0, 128);
            let (l_ref, _) = exp_limits(&asimov_from_nodes(&m, &p0, std::slice::from_ref(&rn)), 0);
            let eps = eps_of(&a_def, s);
            // unclamped r_hat on the r = 1 library Asimov (bisection on dNLL/dr in [-20, 20])
            let a1 = generate_asimov_parametric_at(&m, &m.nominal(1.0)).unwrap();
            let rhat1 = {
                let mut p = m.nominal(1.0);
                let (mut a, mut b) = (-20.0, 20.0);
                for _ in 0..200 {
                    let mid = 0.5 * (a + b);
                    p[0] = mid;
                    let g = a1.nll_and_grad(&p).1[0];
                    if g.is_nan() || g > 0.0 { b = mid; } else { a = mid; }
                }
                0.5 * (a + b)
            };
            println!(
                "LIM kind={kind} sigma={sigma} f={:.4} mean={mean:.5} Beff={be:.0e} Z=1 S={s:.6e} NB={nb:.6e} eps={eps:+.4e} rhatA_def={rhat_def:.4e} rhat(r=1 Asimov, unclamped)-1={:+.4e} pred(-eps*sqrtBeff/Z)={:+.4e} | med: ref={:.8} lib={:.8} mine_def={:.8} prop={:.8} | rel(lib/ref-1)[2.5,16,50,84,97.5]%=[{:+.3},{:+.3},{:+.3},{:+.3},{:+.3}] rel(prop/ref-1)max={:.1e} mine_def_vs_lib={:.1e} t_lib={t_lib:.2}s",
                pk.0,
                rhat1 - 1.0,
                -eps * be.sqrt(),
                l_ref[2], lib[2], l_def[2], l_prop[2],
                100.0 * rel(lib[0], l_ref[0]), 100.0 * rel(lib[1], l_ref[1]), 100.0 * rel(lib[2], l_ref[2]), 100.0 * rel(lib[3], l_ref[3]), 100.0 * rel(lib[4], l_ref[4]),
                (0..5).map(|i| rel(l_prop[i], l_ref[i]).abs()).fold(0.0, f64::max),
                (0..5).map(|i| rel(l_def[i], lib[i]).abs()).fold(0.0, f64::max),
            );
        }
    }
}

// ---------------- 2D / 3D ----------------
fn buildnd(dims: &[(f64, f64, f64, f64, f64)], s: f64, nb: f64) -> ParametricModel {
    // dims: (lo, hi, mean, sigma, lambda)
    let mut m = ParametricModel::new();
    let r = m.add_poi("r", 1.0, (0.0, 1e9)).unwrap();
    let s1 = m.add_constant_param("S", s).unwrap();
    let b1 = m.add_constant_param("NB", nb).unwrap();
    let sig = Pdf::Prod(ProdPdf::factorized(
        dims.iter().enumerate().map(|(i, d)| Pdf::Gaussian(Gaussian { obs_idx: i, mean: ParamRef::Const(d.2), sigma: ParamRef::Const(d.3) })).collect(),
    ));
    let bkg = Pdf::Prod(ProdPdf::factorized(dims.iter().enumerate().map(|(i, d)| Pdf::Exponential(Exponential { obs_idx: i, lambda: ParamRef::Const(d.4) })).collect()));
    let names: Vec<String> = (0..dims.len()).map(|i| format!("x{i}")).collect();
    m.add_channel(ParametricChannel::Unbinned {
        name: "chnd".into(),
        observables: names.clone(),
        domain: dims.iter().map(|d| (d.0, d.1)).collect(),
        components: vec![
            ParamComponent { name: "sig".into(), pdf: sig, yield_ref: ParamRef::from_expr_str("@0 * @1", vec![r, s1]).unwrap(), is_signal: true },
            ParamComponent { name: "bkg".into(), pdf: bkg, yield_ref: ParamRef::Param(b1), is_signal: false },
        ],
        data: UnbinnedDataset::from_columns(names, dims.iter().map(|d| vec![0.5 * (d.0 + d.1)]).collect()).unwrap(),
        masked: false,
        extended: true,
    })
    .unwrap();
    m
}

fn cmd_nd(args: &[String], three: bool) {
    // 2D: x in [100,200] (sigma_x = rx * 100), y in [0,200] (sigma_y = ry * 200)
    let rx: f64 = args[0].parse().unwrap();
    let ry: f64 = args[1].parse().unwrap();
    let npos: usize = args[2].parse().unwrap();
    let beffs: Vec<f64> = args.get(3).map(|s| s.split(',').map(|v| v.parse().unwrap()).collect()).unwrap_or_default();
    let n_uni: usize = args.get(4).map(|v| v.parse().unwrap()).unwrap_or(32);
    let nd = if three { 3 } else { 2 };
    let base_p: f64 = if three { 2.0 } else { 5.0 };
    let mut worst: Option<(f64, Vec<(f64, f64, f64, f64, f64)>)> = None;
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut u = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 11) as f64 / (1u64 << 53) as f64
    };
    for j in 0..npos {
        // random positions inside the middle base panel of each axis (avoids domain edges)
        let mut dims = vec![(100.0, 200.0, 0.0, rx * 100.0, -0.02), (0.0, 200.0, 0.0, ry * 200.0, -0.01)];
        if three {
            dims.push((0.0, 100.0, 0.0, ry * 100.0, -0.015));
        }
        for d in dims.iter_mut() {
            let w = (d.1 - d.0) / base_p;
            let k = (base_p / 2.0).floor();
            d.2 = d.0 + (k + 0.05 + 0.9 * u()) * w;
        }
        let m = buildnd(&dims, 1.0, 1e4);
        let p0 = m.nominal(0.0);
        let t = Instant::now();
        let a_def = generate_asimov_parametric_at(&m, &p0).unwrap();
        let t_def = t.elapsed().as_secs_f64();
        if three {
            // eps from the library gradient alone is exact (no reference needed); proposed 3D tensor mesh too large
            let pn: Vec<usize> = (0..nd).map(|a| proposed_axis_nodes(&m, &p0, a, n_uni, 1e-10, true).len()).collect();
            println!("POS3D j={j} means={:?} sig={:?} eps_def={:+.4e} nodes def={} t_def={t_def:.2e}s proposed nodes/axis={:?}",
                dims.iter().map(|d| (d.2 * 1e4).round() / 1e4).collect::<Vec<_>>(), dims.iter().map(|d| d.3).collect::<Vec<_>>(),
                eps_of(&a_def, 1.0), n_events(&a_def), pn);
            continue;
        }
        let t = Instant::now();
        let pn: Vec<Vec<(f64, f64)>> = (0..nd).map(|a| proposed_axis_nodes(&m, &p0, a, n_uni, 1e-10, true)).collect();
        let a_prop = asimov_from_nodes(&m, &p0, &pn);
        let t_prop = t.elapsed().as_secs_f64();
        let clos = closure(&m, &p0, &pn);
        let e_def = eps_of(&a_def, 1.0);
        let e_prop = eps_of(&a_prop, 1.0);
        println!(
            "POS{nd}D j={j} means={:?} sig={:?} eps_def={e_def:+.4e} eps_prop={e_prop:+.2e} nodes def={} prop={} ({:?}/axis) closure_prop=[{:+.1e},{:+.1e}] t_def={t_def:.2e}s t_prop={t_prop:.2e}s",
            dims.iter().map(|d| (d.2 * 1e4).round() / 1e4).collect::<Vec<_>>(),
            dims.iter().map(|d| d.3).collect::<Vec<_>>(),
            n_events(&a_def), n_events(&a_prop), pn.iter().map(|v| v.len()).collect::<Vec<_>>(), clos[0], clos[1]
        );
        if worst.as_ref().map_or(true, |w| e_def.abs() > w.0.abs()) {
            worst = Some((e_def, dims.clone()));
        }
    }
    if three {
        return;
    }
    let (we, dims) = worst.unwrap();
    println!("WORST{nd}D eps_def={we:+.4e} means={:?}", dims.iter().map(|d| d.2).collect::<Vec<_>>());
    for &be in &beffs {
        let m1 = buildnd(&dims, 1.0, 1.0);
        let p1 = m1.nominal(0.0);
        // kD reference (cheaper than the 1D one): proposed mesh with 2x the uniform panels, tol 1e-12
        let rn: Vec<Vec<(f64, f64)>> = (0..nd).map(|a| proposed_axis_nodes(&m1, &p1, a, 2 * n_uni, 1e-12, true)).collect();
        let i2 = i2_of(&m1, &rn);
        let nb = be * i2;
        let s = be.sqrt();
        let m = buildnd(&dims, s, nb);
        let p0 = m.nominal(0.0);
        let t = Instant::now();
        let lib = asymptotic_limits_parametric(&m, &LimitsOptions { blind: true, ..LimitsOptions::default() }, &combine_fit::quiet).unwrap().expected;
        let t_lib = t.elapsed().as_secs_f64();
        let pn: Vec<Vec<(f64, f64)>> = (0..nd).map(|a| proposed_axis_nodes(&m, &p0, a, n_uni, 1e-10, true)).collect();
        let t = Instant::now();
        let (l_prop, _) = exp_limits(&asimov_from_nodes(&m, &p0, &pn), 0);
        let t_prop = t.elapsed().as_secs_f64();
        let (l_ref, _) = exp_limits(&asimov_from_nodes(&m, &p0, &rn), 0);
        let a_def = generate_asimov_parametric_at(&m, &p0).unwrap();
        let (l_def, rhat) = exp_limits(&a_def, 0);
        println!(
            "LIM{nd}D Beff={be:.0e} Z=1 eps={:+.4e} rhatA={rhat:.3e} med ref={:.6} lib={:.6} prop={:.6} | rel(lib/ref-1)%=[{:+.3},{:+.3},{:+.3},{:+.3},{:+.3}] rel(prop/ref-1)max={:.1e} mine_def_vs_lib={:.1e} t_lib={t_lib:.2}s t_prop_limits={t_prop:.2}s ref_nodes={:?}",
            eps_of(&a_def, s),
            l_ref[2], lib[2], l_prop[2],
            100.0 * rel(lib[0], l_ref[0]), 100.0 * rel(lib[1], l_ref[1]), 100.0 * rel(lib[2], l_ref[2]), 100.0 * rel(lib[3], l_ref[3]), 100.0 * rel(lib[4], l_ref[4]),
            (0..5).map(|i| rel(l_prop[i], l_ref[i]).abs()).fold(0.0, f64::max),
            (0..5).map(|i| rel(l_def[i], lib[i]).abs()).fold(0.0, f64::max),
            rn.iter().map(|v| v.len()).collect::<Vec<_>>()
        );
    }
}

// ---------------- step 4: binned parametric ----------------
fn cmd_binned(args: &[String]) {
    let kind = args.first().map(|s| s.as_str()).unwrap_or("gauss");
    let bw: f64 = args.get(1).map(|v| v.parse().unwrap()).unwrap_or(1.0);
    let mean: f64 = args.get(2).map(|v| v.parse().unwrap()).unwrap_or(500.37);
    let sigma: f64 = args.get(3).map(|v| v.parse().unwrap()).unwrap_or(0.1);
    let nbins = ((HI - LO) / bw).round() as usize;
    let edges: Vec<f64> = (0..=nbins).map(|i| LO + bw * i as f64).collect();
    let mut m = ParametricModel::new();
    let r = m.add_poi("r", 1.0, (0.0, 1e9)).unwrap();
    let s1 = m.add_constant_param("S", 1000.0).unwrap();
    let b1 = m.add_constant_param("NB", 1e6).unwrap();
    m.add_channel(ParametricChannel::BinnedParametric {
        name: "bp".into(),
        observable: "m".into(),
        bin_edges: edges.clone(),
        components: vec![
            ParamComponent { name: "sig".into(), pdf: sig_pdf(kind, mean, sigma), yield_ref: ParamRef::from_expr_str("@0 * @1", vec![r, s1]).unwrap(), is_signal: true },
            ParamComponent { name: "bkg".into(), pdf: Pdf::Exponential(Exponential { obs_idx: 0, lambda: ParamRef::Const(LAM) }), yield_ref: ParamRef::Param(b1), is_signal: false },
        ],
        data: BinnedParametricData::new("m", edges.clone(), vec![0.0; nbins]).unwrap(),
        masked: false,
    })
    .unwrap();
    let p1 = m.nominal(1.0);
    let a = generate_asimov_parametric_at(&m, &p1).unwrap();
    let ParametricChannel::BinnedParametric { data, .. } = &a.channels[0] else { panic!() };
    let tot: f64 = data.counts.iter().sum();
    println!("BINNED kind={kind} binw={bw} mean={mean} sigma={sigma} S=1000 NB=1e6 lam={LAM} total={:.15e} (exact {:.15e}, rel {:+.2e})", tot, 1e6 + 1000.0, tot / (1e6 + 1000.0) - 1.0);
    for (i, c) in data.counts.iter().enumerate() {
        if edges[i + 1] > mean - 5.0 * sigma.max(bw) && edges[i] < mean + 5.0 * sigma.max(bw) {
            println!("BIN {:.6} {:.6} {:.17e}", edges[i], edges[i + 1], c);
        }
    }
}

// ---------------- step 5: conditional observable ----------------
fn cmd_cond(args: &[String]) {
    let n: usize = args[0].parse().unwrap();
    let nseeds: usize = args[1].parse().unwrap();
    let s_tot: f64 = args.get(2).map(|v| v.parse().unwrap()).unwrap_or(30.0);
    let nb: f64 = args.get(3).map(|v| v.parse().unwrap()).unwrap_or(1e4);
    let (lo, hi) = (100.0, 180.0);
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut u = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    // sigma_m ~ lognormal(median 1.5 GeV, 0.35)
    let mut sm: Vec<f64> = (0..n)
        .map(|_| {
            let g = (-2.0 * u().ln()).sqrt() * (2.0 * std::f64::consts::PI * u()).cos();
            1.5 * (0.35 * g).exp()
        })
        .collect();
    let build = |sms: &[f64]| -> ParametricModel {
        let mut m = ParametricModel::new();
        let r = m.add_poi("r", 1.0, (0.0, 1e9)).unwrap();
        let s1 = m.add_constant_param("S", s_tot).unwrap();
        let b1 = m.add_constant_param("NB", nb).unwrap();
        m.add_channel(ParametricChannel::Unbinned {
            name: "cond".into(),
            observables: vec!["m".into(), "sm".into()],
            domain: vec![(lo, hi)],
            components: vec![
                ParamComponent { name: "sig".into(), pdf: Pdf::Gaussian(Gaussian { obs_idx: 0, mean: ParamRef::Const(125.0), sigma: ParamRef::Obs(1) }), yield_ref: ParamRef::from_expr_str("@0 * @1", vec![r, s1]).unwrap(), is_signal: true },
                ParamComponent { name: "bkg".into(), pdf: Pdf::Exponential(Exponential { obs_idx: 0, lambda: ParamRef::Const(-0.02) }), yield_ref: ParamRef::Param(b1), is_signal: false },
            ],
            data: UnbinnedDataset::from_columns(vec!["m".into(), "sm".into()], vec![vec![125.0; sms.len()], sms.to_vec()]).unwrap(),
            masked: false,
            extended: true,
        })
        .unwrap();
        m
    };
    // conditional Asimov from explicit event list and per-event node set
    let cond_asimov = |m: &ParametricModel, sel: &[f64], nodes_for: &dyn Fn(f64) -> Vec<(f64, f64)>| -> ParametricModel {
        let ParametricChannel::Unbinned { domain, components, .. } = &m.channels[0] else { panic!() };
        let p = m.nominal(0.0);
        let mut c0 = Vec::new();
        let mut c1 = Vec::new();
        let mut ws = Vec::new();
        let cp = 1.0 / sel.len() as f64;
        for &s in sel {
            for (x, w) in nodes_for(s) {
                let xv = [x, s];
                let mut d = 0.0;
                for c in components {
                    let y = c.yield_ref.eval(&p);
                    if y != 0.0 {
                        d += y * c.pdf.eval_norm(&xv, domain, &p).unwrap();
                    }
                }
                let wt = cp * w * d;
                if wt.is_finite() && wt > 0.0 {
                    c0.push(x);
                    c1.push(s);
                    ws.push(wt);
                }
            }
        }
        let ds = UnbinnedDataset::from_columns(vec!["m".into(), "sm".into()], vec![c0, c1]).unwrap().with_weights(ws).unwrap();
        m.with_fixed_channel_data(0, ChannelData::Unbinned(ds)).unwrap()
    };
    let lib_nodes = |_s: f64| composite_gl8_nodes(lo, hi, 32, &[125.0]);
    let fine_nodes = |s: f64| {
        let f = Feat { c: 125.0, s, pts: vec![125.0 - 3.0 * s, 125.0 - s, 125.0, 125.0 + s, 125.0 + 3.0 * s] };
        let e = graded_edges(lo, hi, 64, &[f]);
        let mut out = Vec::new();
        for w in e.windows(2) {
            for k in 0..2 {
                gl8_panel(w[0] + (w[1] - w[0]) * k as f64 / 2.0, w[0] + (w[1] - w[0]) * (k + 1) as f64 / 2.0, &mut out);
            }
        }
        out
    };
    // reference: all events, fine nodes
    let m_all = build(&sm);
    let t = Instant::now();
    let (l_true, _) = exp_limits(&cond_asimov(&m_all, &sm, &fine_nodes), 0);
    let t_true = t.elapsed().as_secs_f64();
    let (l_allq, _) = exp_limits(&cond_asimov(&m_all, &sm, &lib_nodes), 0);
    // library node check: library asimov node count and hints
    let a_lib = generate_asimov_parametric_at(&m_all, &m_all.nominal(0.0)).unwrap();
    let stride = (n / 64).max(1);
    let sel: Vec<f64> = (0..n).step_by(stride).map(|e| sm[e]).collect();
    let my_lib = cond_asimov(&m_all, &sel, &lib_nodes);
    let (l_lib_rand, _) = exp_limits(&a_lib, 0);
    let (l_mylib, _) = exp_limits(&my_lib, 0);
    println!(
        "COND N={n} stride={stride} n_sel={} S={s_tot} NB={nb} lib_nodes={} replica_nodes={} | median: TRUE(all ev, fine)={:.8} ({t_true:.1}s) all-ev+lib-quad={:.8} ({:+.3e}) lib(random order)={:.8} ({:+.3e}) replica-vs-lib={:.1e}",
        sel.len(), n_events(&a_lib), n_events(&my_lib), l_true[2], l_allq[2], rel(l_allq[2], l_true[2]), l_lib_rand[2], rel(l_lib_rand[2], l_true[2]),
        rel(l_mylib[2], l_lib_rand[2]).abs()
    );
    let mut sorted = sm.clone();
    sorted.sort_by(f64::total_cmp);
    for (lab, v) in [("ascending", sorted.clone()), ("descending", sorted.iter().rev().cloned().collect::<Vec<_>>())] {
        let m = build(&v);
        let a = generate_asimov_parametric_at(&m, &m.nominal(0.0)).unwrap();
        let (l, _) = exp_limits(&a, 0);
        println!("COND order={lab} lib median={:.8} rel_to_true={:+.4e} all5={:?}", l[2], rel(l[2], l_true[2]), l.iter().map(|x| (x / l_true[2] * 1e5).round() / 1e5).collect::<Vec<_>>());
    }
    // random permutations
    let mut rels = Vec::new();
    for seed in 0..nseeds {
        for i in (1..n).rev() {
            let j = (u() * (i + 1) as f64) as usize;
            sm.swap(i, j.min(i));
        }
        let m = build(&sm);
        let a = generate_asimov_parametric_at(&m, &m.nominal(0.0)).unwrap();
        let (l, _) = exp_limits(&a, 0);
        rels.push(rel(l[2], l_true[2]));
        if seed < 3 {
            println!("COND perm={seed} lib median={:.8} rel_to_true={:+.4e}", l[2], rels[seed]);
        }
    }
    let mean = rels.iter().sum::<f64>() / rels.len() as f64;
    let sd = (rels.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (rels.len() as f64 - 1.0)).sqrt();
    let mx = rels.iter().map(|r| r.abs()).fold(0.0, f64::max);
    println!("COND random perms n={nseeds}: rel(median lib / true - 1) mean={mean:+.4e} sd={sd:.4e} max|.|={mx:.4e}");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args[0].as_str() {
        "eps1d" => cmd_eps1d(&args[1..]),
        "twod" => cmd_nd(&args[1..], false),
        "threed" => cmd_nd(&args[1..], true),
        "binned" => cmd_binned(&args[1..]),
        "cond" => cmd_cond(&args[1..]),
        m => panic!("unknown mode {m}"),
    }
}
