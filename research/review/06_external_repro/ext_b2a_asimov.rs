//! External review experiment (reviewer key b2a): accuracy of the continuous Gauss-Legendre Asimov
//! dataset on narrow resonances. Uses only the crate's public API.
//!
//! Copied verbatim from src/parametric.rs (private items): GL8_HALF (line 37) and
//! composite_gl8_nodes (lines 2534-2565). The copy is validated at run time against the library's
//! own node set (mode `nodes` and the `chk` column of every scan row).
//!
//! Usage: ext_b2a_asimov <mode> key=value ...
#![allow(clippy::too_many_arguments, clippy::needless_range_loop, clippy::excessive_precision)]

use std::collections::HashMap;
use std::time::Instant;

use combine_fit::parametric::{
    asymptotic_limits_parametric, fit_parametric_with, generate_asimov_parametric_at,
    significance_parametric, ChannelData, ParamComponent, ParametricChannel, ParametricFitOptions,
    ParametricModel, UnbinnedDataset,
};
use combine_fit::pdfs::{
    AddMode, AddPdf, BreitWigner, CrystalBall, DoubleCrystalBall, Exponential,
    Gaussian, GenericArg, GenericPdf, ParamRef, Pdf, PowerLaw, ProdPdf, Voigtian,
};
use combine_fit::stats::{norm_isf, norm_ppf, LimitsOptions, SignificanceOptions, QUANTILES};

// ---- verbatim copy of src/parametric.rs:37-42 -------------------------------------------------
const GL8_HALF: [(f64, f64); 4] = [
    (0.183_434_642_495_649_80, 0.362_683_783_378_361_98),
    (0.525_532_409_916_328_99, 0.313_706_645_877_887_29),
    (0.796_666_477_413_626_74, 0.222_381_034_453_374_47),
    (0.960_289_856_497_536_23, 0.101_228_536_290_376_26),
];

// ---- verbatim copy of src/parametric.rs:2534-2565 ---------------------------------------------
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

/// Replica of the hint collection at src/parametric.rs:2610-2616 + src/pdfs/mod.rs:787-802 using the
/// public per-PDF `hints` methods (BreitWigner replicated from mod.rs:795-799).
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

fn collect_hints(components: &[ParamComponent], n_dom: usize, params: &[f64]) -> Vec<Vec<f64>> {
    let mut hints_per_dim: Vec<Vec<f64>> = vec![Vec::new(); n_dom];
    for comp in components {
        let c_obs = comp.pdf.observables();
        if c_obs.len() == 1 && c_obs[0] < n_dom {
            hints_per_dim[c_obs[0]].extend(leaf_hints(&comp.pdf, params));
        }
    }
    hints_per_dim
}

fn unbinned_parts(m: &ParametricModel) -> (&Vec<(f64, f64)>, &Vec<ParamComponent>, &UnbinnedDataset) {
    match &m.channels[0] {
        ParametricChannel::Unbinned { domain, components, data, .. } => (domain, components, data),
        _ => panic!("expected unbinned channel"),
    }
}

/// Total rate density sum_c nu_c p_c(x) at `params`, and per-component densities.
fn densities(m: &ParametricModel, x: &[f64], params: &[f64]) -> (f64, Vec<f64>) {
    let (domain, components, _) = unbinned_parts(m);
    let mut tot = 0.0;
    let mut per = Vec::with_capacity(components.len());
    for c in components {
        let nu = c.yield_ref.eval(params);
        let p = if nu == 0.0 { c.pdf.eval_norm(x, domain, params).unwrap_or(0.0) } else { c.pdf.eval_norm(x, domain, params).unwrap() };
        per.push(nu * p);
        tot += nu * p;
    }
    (tot, per)
}

/// Build an Asimov ParametricModel from explicit per-dimension nodes (tensor product), mirroring
/// generate_asimov_parametric_at (weights = quad_w * density, gobs := params for constraints).
fn asimov_from_nodes(m: &ParametricModel, params: &[f64], dim_nodes: &[Vec<(f64, f64)>]) -> ParametricModel {
    let n_dom = dim_nodes.len();
    let mut cols: Vec<Vec<f64>> = vec![Vec::new(); n_dom];
    let mut weights = Vec::new();
    let mut idx = vec![0usize; n_dom];
    let mut x = vec![0.0; n_dom];
    loop {
        let mut qw = 1.0;
        for d in 0..n_dom {
            let (xd, wd) = dim_nodes[d][idx[d]];
            x[d] = xd;
            qw *= wd;
        }
        let (dens, _) = densities(m, &x, params);
        let w = qw * dens;
        if w.is_finite() && w > 0.0 {
            for d in 0..n_dom {
                cols[d].push(x[d]);
            }
            weights.push(w);
        }
        let mut carry = true;
        for d in (0..n_dom).rev() {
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
    let names = match &m.channels[0] {
        ParametricChannel::Unbinned { observables, .. } => observables.clone(),
        _ => unreachable!(),
    };
    let ds = UnbinnedDataset::from_columns(names, cols).unwrap().with_weights(weights).unwrap();
    let mut out = m.with_fixed_channel_data(0, ChannelData::Unbinned(ds)).unwrap();
    for c in &m.constraints {
        out.gobs[c.index] = params[c.index];
    }
    out
}

fn ref_nodes_1d(lo: f64, hi: f64, n_base: usize, hints: &[f64]) -> Vec<(f64, f64)> {
    composite_gl8_nodes(lo, hi, n_base, hints)
}

// ---- replica of ParametricProfile (src/parametric.rs:3030-3144) with a configurable tolerance ----
struct Prof<'a> {
    model: &'a ParametricModel,
    poi: String,
    best_point: Vec<f64>,
    best_r: f64,
    min_nll: f64,
    solutions: Vec<(f64, Vec<f64>)>,
    opts: ParametricFitOptions,
    nfits: usize,
}

impl<'a> Prof<'a> {
    fn new(model: &'a ParametricModel, hint_r: Option<f64>, tol: f64) -> Self {
        let poi_idx = model.primary_poi().unwrap();
        let poi = model.names[poi_idx].clone();
        let (lo, hi) = model.bounds[poi_idx];
        let opts = ParametricFitOptions { tolerance: tol, max_newton: 100, sumw2_error: false, compute_covariance: false };
        let mut best = fit_parametric_with(model, &[], None, &opts, &combine_fit::quiet).unwrap();
        let start0 = model.with_value(&model.initial, &poi, 0.0_f64.clamp(lo, hi)).unwrap();
        let alt0 = fit_parametric_with(model, &[], Some(&start0), &opts, &combine_fit::quiet).unwrap();
        if alt0.nll.is_finite() && (!best.nll.is_finite() || alt0.nll < best.nll) {
            best = alt0;
        }
        if let Some(hr) = hint_r {
            let sh = model.with_value(&model.initial, &poi, hr.clamp(lo, hi)).unwrap();
            let alt = fit_parametric_with(model, &[], Some(&sh), &opts, &combine_fit::quiet).unwrap();
            if alt.nll.is_finite() && (!best.nll.is_finite() || alt.nll < best.nll) {
                best = alt;
            }
        }
        let best_r = best.point[poi_idx];
        Self {
            model,
            poi,
            best_point: best.point.clone(),
            best_r,
            min_nll: best.nll,
            solutions: vec![(best_r, best.point)],
            opts,
            nfits: 3,
        }
    }
    fn nll(&mut self, r: f64) -> f64 {
        let mut near = 0usize;
        for (i, (x, _)) in self.solutions.iter().enumerate() {
            if (x - r).abs() < (self.solutions[near].0 - r).abs() {
                near = i;
            }
        }
        let fixed = vec![(self.poi.clone(), r)];
        self.nfits += 1;
        let Ok(mut res) = fit_parametric_with(self.model, &fixed, Some(&self.solutions[near].1), &self.opts, &combine_fit::quiet) else {
            return f64::NAN;
        };
        if (self.solutions[near].0 - self.best_r).abs() > 0.0 {
            self.nfits += 1;
            if let Ok(alt) = fit_parametric_with(self.model, &fixed, Some(&self.best_point), &self.opts, &combine_fit::quiet) {
                if alt.nll.is_finite() && (!res.nll.is_finite() || alt.nll < res.nll) {
                    res = alt;
                }
            }
        }
        if res.nll.is_finite() {
            if let Some(e) = self.solutions.iter_mut().find(|(x, _)| *x == r) {
                e.1 = res.point;
            } else {
                self.solutions.push((r, res.point));
            }
        }
        res.nll
    }
    fn q(&mut self, r: f64) -> f64 {
        let q = 2.0 * (self.nll(r) - self.min_nll);
        if q.is_nan() { q } else { q.max(0.0) }
    }
}

/// Replica of prepare_asimov_poi_bounds (src/parametric.rs:3389-3406) for mu0 = 0.
fn prep_bounds_b_only(am: &mut ParametricModel) {
    let p = am.primary_poi().unwrap();
    am.bounds[p].0 = 0.0;
    am.bounds[p].1 = f64::INFINITY;
}

/// Replica of compute_exp_on for mu0 = 0, CLs rule (src/parametric.rs:3486-3535).
/// Returns ([5 limits], best_r, [q at probe mus]).
fn expected_limits_on(am: &ParametricModel, tol: f64, probes: &[f64]) -> ([f64; 5], f64, Vec<f64>, usize) {
    let mut pa = Prof::new(am, Some(0.0), tol);
    let alpha = 0.05;
    let mut expected = [f64::NAN; 5];
    for (i, &(_, p)) in QUANTILES.iter().enumerate() {
        let n_q = norm_ppf(p);
        let s_q = n_q + norm_isf(alpha * p);
        let target = s_q * s_q;
        let mut f = |r: f64| target - pa.q(r);
        let start = if i > 2 && expected[2].is_finite() { expected[2] } else { 1.0 };
        // bracket_above
        let mut offset = start.max(1e-3);
        let mut hi = f64::NAN;
        for _ in 0..80 {
            let h = offset;
            if f(h) < 0.0 {
                hi = h;
                break;
            }
            offset *= 2.0;
        }
        expected[i] = match combine_fit::roots::brentq(&mut f, 0.0, hi, 1e-12, 1e-10, 200) {
            Ok(v) => v,
            Err(_) => {
                // q(0) > target can happen when the Asimov best fit is > 0: bracket from best_r
                f64::NAN
            }
        };
    }
    // if best_r > 0 the root may sit above best_r: redo NaNs from best_r
    let best_r = pa.best_r;
    for (i, &(_, p)) in QUANTILES.iter().enumerate() {
        if expected[i].is_nan() && best_r > 0.0 {
            let n_q = norm_ppf(p);
            let s_q = n_q + norm_isf(alpha * p);
            let target = s_q * s_q;
            let mut f = |r: f64| target - pa.q(r);
            let mut offset = best_r.max(1e-3);
            let mut hi = f64::NAN;
            for _ in 0..80 {
                if f(best_r + offset) < 0.0 {
                    hi = best_r + offset;
                    break;
                }
                offset *= 2.0;
            }
            if let Ok(v) = combine_fit::roots::brentq(&mut f, best_r, hi, 1e-12, 1e-10, 200) {
                expected[i] = v;
            }
        }
    }
    let qs: Vec<f64> = probes.iter().map(|&r| pa.q(r)).collect();
    (expected, best_r, qs, pa.nfits)
}

/// Expected significance on an Asimov generated at mu=1: q0 = 2 (NLL(0) - min), capped (r >= 0).
fn significance_on(am: &ParametricModel, tol: f64) -> (f64, f64) {
    let mut m = am.clone();
    let p = m.primary_poi().unwrap();
    m.bounds[p].0 = 0.0;
    let mut pr = Prof::new(&m, Some(1.0), tol);
    let null = pr.nll(0.0);
    let q0 = (2.0 * (null - pr.min_nll)).max(0.0);
    (q0.sqrt(), pr.best_r)
}

// ---------------------------------------------------------------------------------------------
#[derive(Clone, Debug)]
struct Cfg {
    lo: f64,
    hi: f64,
    sig: String,   // gauss | dcb | cb | voigt | bw | addgauss | genericgauss | prodgauss
    bkg: String,   // exp | pow | bern
    mass: f64,
    sigma: f64,
    width: f64,    // voigt/bw Gamma
    nb: f64,       // total background yield
    zs: f64,       // S = zs * sqrt(B_eff)  (B_eff = 2 sqrt(pi) sigma b(M))
    float_bkg: bool,
    lam: f64,
    mean_unc: f64, // >0: mean = M + mean_unc * theta_m (theta ~ N(0,1))
    res_unc: f64,  // >0: sigma = sigma0 * (1 + res_unc * theta_s)
    mean_free: bool, // mean is a free (unconstrained) parameter
    nref: usize,   // reference base panels
    tol: f64,
    beff: f64,     // >0: choose nb so that B_eff equals this value
}

fn parse_args() -> (String, HashMap<String, String>) {
    let mut it = std::env::args().skip(1);
    let mode = it.next().unwrap_or_else(|| "help".into());
    let mut kv = HashMap::new();
    for a in it {
        if let Some((k, v)) = a.split_once('=') {
            kv.insert(k.to_string(), v.to_string());
        }
    }
    (mode, kv)
}

fn getf(kv: &HashMap<String, String>, k: &str, d: f64) -> f64 {
    kv.get(k).map(|v| v.parse().unwrap()).unwrap_or(d)
}
fn gets(kv: &HashMap<String, String>, k: &str, d: &str) -> String {
    kv.get(k).cloned().unwrap_or_else(|| d.to_string())
}
fn getl(kv: &HashMap<String, String>, k: &str, d: &str) -> Vec<f64> {
    gets(kv, k, d).split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect()
}

fn cfg_from(kv: &HashMap<String, String>) -> Cfg {
    Cfg {
        lo: getf(kv, "lo", 100.0),
        hi: getf(kv, "hi", 1000.0),
        sig: gets(kv, "sig", "gauss"),
        bkg: gets(kv, "bkg", "exp"),
        mass: getf(kv, "mass", 500.0),
        sigma: getf(kv, "sigma", 5.0),
        width: getf(kv, "width", 0.0),
        nb: getf(kv, "nb", 1e6),
        zs: getf(kv, "zs", 1.0),
        float_bkg: getf(kv, "floatbkg", 0.0) != 0.0,
        lam: getf(kv, "lam", -0.004),
        mean_unc: getf(kv, "meanunc", 0.0),
        res_unc: getf(kv, "resunc", 0.0),
        mean_free: getf(kv, "meanfree", 0.0) != 0.0,
        nref: getf(kv, "nref", 6400.0) as usize,
        tol: getf(kv, "tol", 1e-9),
        beff: getf(kv, "beff", 0.0),
    }
}

/// Signal PDF for the configured shape. `mean`/`sigma` are ParamRefs.
fn signal_pdf(c: &Cfg, mean: ParamRef, sigma: ParamRef) -> Pdf {
    match c.sig.as_str() {
        "gauss" => Pdf::Gaussian(Gaussian { obs_idx: 0, mean, sigma }),
        "cb" => Pdf::CrystalBall(CrystalBall { obs_idx: 0, mean, sigma, alpha: ParamRef::Const(1.5), n: ParamRef::Const(3.0) }),
        "dcb" => Pdf::DoubleCrystalBall(DoubleCrystalBall {
            obs_idx: 0,
            mean,
            sigma,
            alpha_l: ParamRef::Const(1.4),
            n_l: ParamRef::Const(4.0),
            alpha_r: ParamRef::Const(1.6),
            n_r: ParamRef::Const(5.0),
        }),
        "voigt" => Pdf::Voigtian(Voigtian { obs_idx: 0, mean, width: ParamRef::Const(c.width), sigma }),
        "bw" => Pdf::BreitWigner(BreitWigner { obs_idx: 0, mean, width: ParamRef::Const(c.width) }),
        // Single Gaussian wrapped in a one-term AddPdf (fractions mode, 1 pdf / 0 coeffs): Pdf::Add => no hints.
        "addgauss" => Pdf::Add(AddPdf {
            pdfs: vec![Pdf::Gaussian(Gaussian { obs_idx: 0, mean, sigma })],
            coeffs: vec![],
            mode: AddMode::Fractions { recursive: false },
        }),
        // Double Gaussian (core + 2x wider tail, f_core = 0.7) as a RooAddPdf-like signal model: no hints.
        "add2gauss" => {
            let wide = match &sigma {
                ParamRef::Const(s) => ParamRef::Const(2.0 * s),
                _ => panic!("add2gauss needs const sigma"),
            };
            Pdf::Add(AddPdf {
                pdfs: vec![
                    Pdf::Gaussian(Gaussian { obs_idx: 0, mean: mean.clone(), sigma }),
                    Pdf::Gaussian(Gaussian { obs_idx: 0, mean, sigma: wide }),
                ],
                coeffs: vec![ParamRef::Const(0.7)],
                mode: AddMode::Fractions { recursive: false },
            })
        }
        // RooGenericPdf Gaussian: exp(-0.5*((x-m)/s)^2): Pdf::Generic => no hints.
        "genericgauss" => Pdf::Generic(
            GenericPdf::from_str(
                "exp(-0.5*((@0-@1)/@2)*((@0-@1)/@2))",
                vec![GenericArg::Obs(0), GenericArg::Param(mean), GenericArg::Param(sigma)],
            )
            .unwrap(),
        ),
        // Gaussian wrapped in a single-factor ProdPdf: Pdf::Prod => no hints.
        "prodgauss" => Pdf::Prod(ProdPdf::factorized(vec![Pdf::Gaussian(Gaussian { obs_idx: 0, mean, sigma })])),
        other => panic!("unknown sig {other}"),
    }
}

fn bkg_pdf(c: &Cfg, lam: ParamRef) -> Pdf {
    match c.bkg.as_str() {
        "exp" => Pdf::Exponential(Exponential { obs_idx: 0, lambda: lam }),
        // power law x^alpha with alpha = lam * 1000 (lam=-0.004 -> alpha=-4)
        "pow" => {
            let a = match lam {
                ParamRef::Const(v) => ParamRef::Const(v * 1000.0),
                ParamRef::Param(i) => ParamRef::from_expr_str("1000.0 * @0", vec![i]).unwrap(),
                _ => unreachable!(),
            };
            Pdf::PowerLaw(PowerLaw { obs_idx: 0, alpha: a })
        }
        other => panic!("unknown bkg {other}"),
    }
}

struct Built {
    model: ParametricModel,
    nb: f64,
    s_yield: f64,
    b_eff: f64,
    b_dens: f64,
}

fn build(c_in: &Cfg) -> Built {
    let mut c_owned = c_in.clone();
    if c_owned.beff > 0.0 {
        // B_eff = 2 sqrt(pi) * scale * nb * p_b(M)  =>  nb = beff / (2 sqrt(pi) scale p_b(M))
        let bp = bkg_pdf(&c_owned, ParamRef::Const(c_owned.lam));
        let pb = bp.eval_norm(&[c_owned.mass], &[(c_owned.lo, c_owned.hi)], &[]).unwrap();
        let scale = if c_owned.sig == "bw" { c_owned.width } else { (c_owned.sigma * c_owned.sigma + 0.25 * c_owned.width * c_owned.width).sqrt() };
        c_owned.nb = c_owned.beff / (2.0 * std::f64::consts::PI.sqrt() * scale * pb);
    }
    let c = &c_owned;
    let mut m = ParametricModel::new();
    let r = m.add_poi("r", 1.0, (0.0, 1e9)).unwrap();
    let s0 = m.add_constant_param("S0", 1.0).unwrap();
    let nb = if c.float_bkg {
        m.add_param("nbkg", c.nb, (c.nb * 1e-3, c.nb * 1e3)).unwrap()
    } else {
        m.add_constant_param("nbkg", c.nb).unwrap()
    };
    let lam_ref = if c.float_bkg {
        let i = m.add_param("lam", c.lam, (-0.05, -1e-5)).unwrap();
        ParamRef::Param(i)
    } else {
        ParamRef::Const(c.lam)
    };
    let mean_ref = if c.mean_free {
        let i = m.add_param("mean", c.mass, (c.lo, c.hi)).unwrap();
        ParamRef::Param(i)
    } else if c.mean_unc > 0.0 {
        let i = m.add_param("theta_m", 0.0, (-7.0, 7.0)).unwrap();
        m.add_gaussian_constraint(i, 0.0, 1.0).unwrap();
        ParamRef::from_expr_str(&format!("{:.17e} + {:.17e} * @0", c.mass, c.mean_unc), vec![i]).unwrap()
    } else {
        ParamRef::Const(c.mass)
    };
    let sigma_ref = if c.res_unc > 0.0 {
        let i = m.add_param("theta_s", 0.0, (-4.0, 4.0)).unwrap();
        m.add_gaussian_constraint(i, 0.0, 1.0).unwrap();
        ParamRef::from_expr_str(&format!("{:.17e} * (1.0 + {:.17e} * @0)", c.sigma, c.res_unc), vec![i]).unwrap()
    } else {
        ParamRef::Const(c.sigma)
    };
    let spdf = signal_pdf(c, mean_ref, sigma_ref);
    let bpdf = bkg_pdf(c, lam_ref);
    let domain = vec![(c.lo, c.hi)];
    let nominal: Vec<f64> = m.initial.clone();
    let b_dens = c.nb * bpdf.eval_norm(&[c.mass], &domain, &nominal).unwrap();
    // effective background under the peak: B_eff = S^2 / int s^2/b ; for a Gaussian = 2 sqrt(pi) sigma b
    let scale = if c.sig == "bw" { c.width } else { (c.sigma * c.sigma + 0.25 * c.width * c.width).sqrt() };
    let b_eff = 2.0 * std::f64::consts::PI.sqrt() * scale * b_dens;
    let s_yield = c.zs * b_eff.sqrt();
    m.initial[s0] = s_yield;
    m.bounds[s0] = (s_yield, s_yield);
    m.gobs[s0] = s_yield;
    let ds = UnbinnedDataset::from_1d("m", vec![0.5 * (c.lo + c.hi)]).unwrap();
    m.add_channel(ParametricChannel::Unbinned {
        name: "ch".into(),
        observables: vec!["m".into()],
        domain,
        components: vec![
            ParamComponent { name: "sig".into(), pdf: spdf, yield_ref: ParamRef::from_expr_str("@0 * @1", vec![r, s0]).unwrap(), is_signal: true },
            ParamComponent { name: "bkg".into(), pdf: bpdf, yield_ref: ParamRef::Param(nb), is_signal: false },
        ],
        data: ds,
        masked: false,
        extended: true,
    })
    .unwrap();
    Built { model: m, nb: c.nb, s_yield, b_eff, b_dens }
}

/// Quadrature diagnostics of an Asimov dataset generated at mu=0: (sumW, S_quad per unit mu, I_quad).
fn quad_diag(m: &ParametricModel, asimov: &ParametricModel, params_gen: &[f64]) -> (f64, f64, f64) {
    let (_, _, data) = unbinned_parts(asimov);
    let ws = data.weights.as_ref().unwrap();
    let mut p1 = params_gen.to_vec();
    let poi = m.primary_poi().unwrap();
    p1[poi] = 1.0;
    let mut sumw = 0.0;
    let mut s_quad = 0.0;
    let mut i_quad = 0.0;
    let nd = data.columns.len();
    let mut x = vec![0.0; nd];
    for e in 0..ws.len() {
        for d in 0..nd {
            x[d] = data.columns[d][e];
        }
        let (dens_gen, _) = densities(m, &x, params_gen);
        let (_, per1) = densities(m, &x, &p1);
        let alpha = ws[e] / dens_gen;
        let s = per1[0];
        let b: f64 = per1[1..].iter().sum();
        sumw += ws[e];
        s_quad += alpha * s;
        i_quad += alpha * s * s / b;
    }
    (sumw, s_quad, i_quad)
}

fn node_check(lib: &ParametricModel, mine: &ParametricModel) -> f64 {
    let (_, _, a) = unbinned_parts(lib);
    let (_, _, b) = unbinned_parts(mine);
    if a.num_events() != b.num_events() {
        return f64::INFINITY;
    }
    let mut worst = 0.0_f64;
    for d in 0..a.columns.len() {
        for e in 0..a.num_events() {
            worst = worst.max((a.columns[d][e] - b.columns[d][e]).abs());
        }
    }
    let (wa, wb) = (a.weights.as_ref().unwrap(), b.weights.as_ref().unwrap());
    for e in 0..wa.len() {
        worst = worst.max(((wa[e] - wb[e]) / wa[e]).abs());
    }
    worst
}

fn rel(a: f64, b: f64) -> f64 {
    a / b - 1.0
}

/// One full comparison row for a 1D configuration.
fn run_row(c: &Cfg, label: &str, do_sig: bool) {
    let b = build(c);
    let m = &b.model;
    let (domain, components, _) = unbinned_parts(m);
    let nom0 = m.nominal(0.0);
    let t0 = Instant::now();
    let lib_as = generate_asimov_parametric_at(m, &nom0).unwrap();
    let t_gen = t0.elapsed().as_secs_f64();
    let n_nodes = unbinned_parts(&lib_as).2.num_events();
    // my replica of the default nodes (validates the verbatim copy)
    let hints = collect_hints(components, 1, &nom0);
    let my_default = asimov_from_nodes(m, &nom0, &[composite_gl8_nodes(domain[0].0, domain[0].1, 32, &hints[0])]);
    let chk = node_check(&lib_as, &my_default);
    // reference
    let ref_as = asimov_from_nodes(m, &nom0, &[ref_nodes_1d(domain[0].0, domain[0].1, c.nref, &hints[0])]);
    let (sumw_d, sq_d, iq_d) = quad_diag(m, &lib_as, &nom0);
    let (sumw_r, sq_r, iq_r) = quad_diag(m, &ref_as, &nom0);
    let s_true = b.s_yield;

    // library driver (blind expected limits on its own Asimov)
    let t1 = Instant::now();
    let lib_lim = asymptotic_limits_parametric(m, &LimitsOptions { blind: true, ..LimitsOptions::default() }, &combine_fit::quiet);
    let t_lim = t1.elapsed().as_secs_f64();
    // replica pipeline on library Asimov and on the reference Asimov
    let mut a_d = lib_as.clone();
    prep_bounds_b_only(&mut a_d);
    let mut a_r = ref_as.clone();
    prep_bounds_b_only(&mut a_r);
    let (lim_r, best_r_r, _, _) = expected_limits_on(&a_r, c.tol, &[]);
    let probes: Vec<f64> = [0.5, 1.0, 2.0].iter().map(|f| f * lim_r[2]).collect();
    let (lim_r, _, q_r, _) = { let (l, _b, q, n) = expected_limits_on(&a_r, c.tol, &probes); (l, _b, q, n) };
    let (lim_d, best_r_d, q_d, _) = expected_limits_on(&a_d, c.tol, &probes);

    print!(
        "{label} sig={} bkg={} M={:.4} sigma={} nb={:.15e} Beff={:.4e} S={:.15e} nodes={} chk={:.1e} | dSumW={:+.3e} dS/S={:+.3e} dI/I={:+.3e} (ref: dS/S={:+.1e} dSumW={:+.1e})",
        c.sig, c.bkg, c.mass, c.sigma, b.nb, b.b_eff, s_true, n_nodes, chk,
        rel(sumw_d, b.nb), rel(sq_d, s_true), rel(iq_d, iq_r), rel(sq_r, s_true), rel(sumw_r, b.nb)
    );
    print!(" | rhatA: def={:.3e} ref={:.3e}", best_r_d, best_r_r);
    match &lib_lim {
        Ok(l) => {
            print!(" | LIB exp=[{:.10},{:.10},{:.10},{:.10},{:.10}]", l.expected[0], l.expected[1], l.expected[2], l.expected[3], l.expected[4]);
            print!(" REPL-LIB max|rel|={:.1e}", (0..5).map(|i| rel(lim_d[i], l.expected[i]).abs()).fold(0.0, f64::max));
        }
        Err(e) => print!(" | LIB ERROR: {e}"),
    }
    print!(" | REF exp=[{:.10},{:.10},{:.10},{:.10},{:.10}]", lim_r[0], lim_r[1], lim_r[2], lim_r[3], lim_r[4]);
    let lib_e = lib_lim.as_ref().map(|l| l.expected).unwrap_or([f64::NAN; 5]);
    print!(
        " | relerr(LIB/REF-1)=[{:+.3e},{:+.3e},{:+.3e},{:+.3e},{:+.3e}]",
        rel(lib_e[0], lim_r[0]), rel(lib_e[1], lim_r[1]), rel(lib_e[2], lim_r[2]), rel(lib_e[3], lim_r[3]), rel(lib_e[4], lim_r[4])
    );
    print!(
        " | qA(def)/qA(ref)-1 at [0.5,1,2]x med = [{:+.3e},{:+.3e},{:+.3e}] qA_ref=[{:.5},{:.5},{:.5}]",
        rel(q_d[0], q_r[0]), rel(q_d[1], q_r[1]), rel(q_d[2], q_r[2]), q_r[0], q_r[1], q_r[2]
    );
    // sigma_mu = mu / sqrt(qA(mu)) at the median limit
    let smu_d = probes[1] / q_d[1].sqrt();
    let smu_r = probes[1] / q_r[1].sqrt();
    print!(" sigmu(def/ref-1)={:+.3e}", rel(smu_d, smu_r));
    print!(" t_gen={:.4}s t_lim={:.3}s", t_gen, t_lim);

    if do_sig {
        let nom1 = m.nominal(1.0);
        let lib_sig = significance_parametric(m, &SignificanceOptions { expected: true, expect_signal: 1.0, ..SignificanceOptions::default() }, &combine_fit::quiet);
        let hints1 = collect_hints(components, 1, &nom1);
        let ref1 = asimov_from_nodes(m, &nom1, &[ref_nodes_1d(domain[0].0, domain[0].1, c.nref, &hints1[0])]);
        let (z_r, rhat_r) = significance_on(&ref1, c.tol);
        let lib1 = generate_asimov_parametric_at(m, &nom1).unwrap();
        let (z_d, rhat_d) = significance_on(&lib1, c.tol);
        let (_, _, d1) = unbinned_parts(&lib1);
        let sumw1 = d1.sum_weights;
        match lib_sig {
            Ok(s) => print!(
                " | SIG zs={} LIB Z={:.10} (repl {:.10}) REF Z={:.10} relerr={:+.3e} abs={:+.3e} rhat(def)={:.6} rhat(ref)={:.6} dSumW1={:+.3e}",
                c.zs, s.significance, z_d, z_r, rel(s.significance, z_r), s.significance - z_r, rhat_d, rhat_r, rel(sumw1, b.nb + s_true)
            ),
            Err(e) => print!(" | SIG LIB ERROR {e}"),
        }
    }
    println!();
}

fn main() {
    let (mode, kv) = parse_args();
    match mode.as_str() {
        "nodes" => {
            // Print the default node/panel structure near the peak.
            let c = cfg_from(&kv);
            let b = build(&c);
            let m = &b.model;
            let nom0 = m.nominal(0.0);
            let lib_as = generate_asimov_parametric_at(m, &nom0).unwrap();
            let (domain, components, _) = unbinned_parts(m);
            let hints = collect_hints(components, 1, &nom0);
            println!("hints = {:?}", hints[0]);
            let (_, _, data) = unbinned_parts(&lib_as);
            let n = data.num_events();
            println!("nodes = {} (panels = {})  base h = {}", n, n / 8, (domain[0].1 - domain[0].0) / 32.0);
            let my_default = asimov_from_nodes(m, &nom0, &[composite_gl8_nodes(domain[0].0, domain[0].1, 32, &hints[0])]);
            println!("replica-vs-library node check (max abs dx / rel dw) = {:.3e}", node_check(&lib_as, &my_default));
            let xs = &data.columns[0];
            // reconstruct panel edges from node groups of 8
            let mut edges = Vec::new();
            for p in 0..(n / 8) {
                let a = xs[p * 8];
                let z = xs[p * 8 + 7];
                // GL8 extreme nodes at mid -+ 0.96029 half
                let mid = 0.5 * (a + z);
                let half = 0.5 * (z - a) / 0.960_289_856_497_536_23;
                edges.push((mid - half, mid + half));
            }
            for (a, z) in &edges {
                if *z > c.mass - 40.0 && *a < c.mass + 40.0 {
                    println!("  panel [{:.6}, {:.6}] width {:.6} = {:.3} sigma", a, z, z - a, (z - a) / c.sigma);
                }
            }
        }
        "row" => {
            let c = cfg_from(&kv);
            let do_sig = getf(&kv, "dosig", 1.0) != 0.0;
            run_row(&c, &gets(&kv, "label", "row"), do_sig);
        }
        "scan" => {
            // sweep sigma list x position list (fraction of base panel) x nb list
            let base = cfg_from(&kv);
            let sigmas = getl(&kv, "sigmas", "20,5,2,1,0.5,0.2,0.1");
            let fracs = getl(&kv, "fracs", "0,0.02,0.1,0.25,0.5,0.75,0.9,0.98");
            let nbs = getl(&kv, "nbs", "1e6");
            let panel = getf(&kv, "panel", 14.0);
            let do_sig = getf(&kv, "dosig", 1.0) != 0.0;
            let h = (base.hi - base.lo) / 32.0;
            for &nb in &nbs {
                for &s in &sigmas {
                    for &f in &fracs {
                        let mut c = base.clone();
                        c.nb = nb;
                        c.sigma = s;
                        c.mass = base.lo + (panel + f) * h;
                        run_row(&c, &format!("f={f}"), do_sig);
                    }
                }
            }
        }
        "masses" => {
            // explicit mass list
            let base = cfg_from(&kv);
            let sigmas = getl(&kv, "sigmas", "1");
            let masses = getl(&kv, "masses", "500");
            let do_sig = getf(&kv, "dosig", 1.0) != 0.0;
            for &s in &sigmas {
                for &mm in &masses {
                    let mut c = base.clone();
                    c.sigma = s;
                    c.mass = mm;
                    run_row(&c, "m", do_sig);
                }
            }
        }
        "timing" => {
            // cost of Asimov generation and of the blind limit as a function of base panel count
            let c = cfg_from(&kv);
            let b = build(&c);
            let m = &b.model;
            let nom0 = m.nominal(0.0);
            let (domain, components, _) = unbinned_parts(m);
            let hints = collect_hints(components, 1, &nom0);
            for &nb in &[32usize, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384] {
                let t0 = Instant::now();
                let mut reps = 0;
                let mut a = asimov_from_nodes(m, &nom0, &[composite_gl8_nodes(domain[0].0, domain[0].1, nb, &hints[0])]);
                while t0.elapsed().as_secs_f64() < 0.2 {
                    a = asimov_from_nodes(m, &nom0, &[composite_gl8_nodes(domain[0].0, domain[0].1, nb, &hints[0])]);
                    reps += 1;
                }
                let t_gen = t0.elapsed().as_secs_f64() / (reps.max(1) as f64);
                prep_bounds_b_only(&mut a);
                let t1 = Instant::now();
                let (lim, _, _, nfits) = expected_limits_on(&a, 1e-6, &[]);
                let t_lim = t1.elapsed().as_secs_f64();
                let t2 = Instant::now();
                let mut k = 0;
                while t2.elapsed().as_secs_f64() < 0.2 {
                    let _ = a.nll_and_grad(&nom0);
                    k += 1;
                }
                let t_nll = t2.elapsed().as_secs_f64() / k as f64;
                println!(
                    "n_base={nb:6} nodes={:7} t_gen={:.3e}s t_nll_and_grad={:.3e}s t_5limits={:.3}s ({} fits) median={:.8}",
                    unbinned_parts(&a).2.num_events(), t_gen, t_nll, t_lim, nfits, lim[2]
                );
            }
        }
        "convergence" => {
            // reference convergence: median limit vs n_base
            let c = cfg_from(&kv);
            let b = build(&c);
            let m = &b.model;
            let nom0 = m.nominal(0.0);
            let (domain, components, _) = unbinned_parts(m);
            let hints = collect_hints(components, 1, &nom0);
            let use_hints = getf(&kv, "hints", 1.0) != 0.0;
            let hv: Vec<f64> = if use_hints { hints[0].clone() } else { Vec::new() };
            let mut prev = f64::NAN;
            for &nb in &[32usize, 64, 128, 256, 512, 1024, 2048, 4096, 6400, 12800, 25600] {
                let mut a = asimov_from_nodes(m, &nom0, &[composite_gl8_nodes(domain[0].0, domain[0].1, nb, &hv)]);
                let (sumw, sq, iq) = quad_diag(m, &a, &nom0);
                prep_bounds_b_only(&mut a);
                let (lim, br, _, _) = expected_limits_on(&a, c.tol, &[]);
                println!(
                    "n_base={nb:6} hints={} h/sigma={:.4} dSumW={:+.3e} dS/S={:+.3e} I={:.10e} rhatA={:.3e} exp=[{:.9},{:.9},{:.9},{:.9},{:.9}] d(med)={:+.3e}",
                    use_hints, (domain[0].1 - domain[0].0) / nb as f64 / c.sigma, rel(sumw, b.nb), rel(sq, b.s_yield), iq, br,
                    lim[0], lim[1], lim[2], lim[3], lim[4], rel(lim[2], prev)
                );
                prev = lim[2];
            }
        }
        "geom" => {
            // pure quadrature diagnostics of the library Asimov (mu=0) vs peak position; no fits
            let base = cfg_from(&kv);
            let sigmas = getl(&kv, "sigmas", "20,5,2,1,0.5,0.2,0.1");
            let nf = getf(&kv, "nf", 200.0) as usize;
            let panel = getf(&kv, "panel", 14.0);
            let h = (base.hi - base.lo) / 32.0;
            let verbose = getf(&kv, "verbose", 0.0) != 0.0;
            for &s in &sigmas {
                let (mut worst_s, mut worst_f, mut best_s, mut sum_abs) = (0.0_f64, 0.0, f64::INFINITY, 0.0);
                let (mut worst_i, mut max_pos) = (0.0_f64, 0.0_f64);
                for k in 0..nf {
                    let f = (k as f64 + 0.5) / nf as f64;
                    let mut c = base.clone();
                    c.sigma = s;
                    c.mass = base.lo + (panel + f) * h;
                    let b = build(&c);
                    let m = &b.model;
                    let nom0 = m.nominal(0.0);
                    let lib_as = generate_asimov_parametric_at(m, &nom0).unwrap();
                    let (domain, components, _) = unbinned_parts(m);
                    let hints = collect_hints(components, 1, &nom0);
                    let ref_as = asimov_from_nodes(m, &nom0, &[ref_nodes_1d(domain[0].0, domain[0].1, c.nref, &hints[0])]);
                    let (_, sq, iq) = quad_diag(m, &lib_as, &nom0);
                    let (_, sqr, iqr) = quad_diag(m, &ref_as, &nom0);
                    let ds = rel(sq, b.s_yield);
                    let di = rel(iq, iqr);
                    if verbose {
                        println!("  sigma={s} f={f:.4} M={:.4} dS/S={:+.4e} dI/I={:+.4e} ref dS/S={:+.1e}", c.mass, ds, di, rel(sqr, b.s_yield));
                    }
                    if ds.abs() > worst_s.abs() {
                        worst_s = ds;
                        worst_f = f;
                    }
                    max_pos = max_pos.max(ds);
                    best_s = best_s.min(ds.abs());
                    sum_abs += ds.abs();
                    if di.abs() > worst_i.abs() {
                        worst_i = di;
                    }
                }
                println!(
                    "sig={} sigma={s} sigma/width={:.2e} h/sigma={:.2}: dS/S worst={:+.4e} (at f={:.4}) most-positive={:+.3e} mean|dS/S|={:.4e} min|dS/S|={:.2e} ; worst dI/I={:+.3e}",
                    base.sig, s / (base.hi - base.lo), h / s, worst_s, worst_f, max_pos, sum_abs / nf as f64, best_s, worst_i
                );
            }
        }
        _ => {
            eprintln!("modes: nodes | row | scan | masses | timing | convergence");
        }
    }
}
