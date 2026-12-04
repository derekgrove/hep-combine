//! T1/eng (Round 2): randomized finite-difference checks of the binned engine.
//!
//! usage: eng_gradcheck <index.txt> <points_per_card> <seed> [only_card_substring]
//!
//! For every card listed in index.txt (written by ext2_eng_mk_random_cards.py) and random parameter points:
//!  (G) analytic gradient `Model::nll_and_grad` vs Richardson central differences of `Model::nll`
//!      (at a detected kink: one-sided Richardson derivatives, analytic must lie between them);
//!  (D) `krylov::directional_decomposition` nll/grad vs `Model::nll_and_grad` (two implementations);
//!  (H) `krylov::hvp` vs Richardson central differences of the analytic gradient along v
//!      (at a kink of the gradient: hvp must match one of the one-sided directional derivatives);
//!  (Q) at the library fit's minimum: `hessian_diag` vs the FD diagonal, and `poi_covariance_matrix_free`,
//!      `FitResult.errors` vs the inverse of the free block of the FD Hessian.
//! Points: random lnN / morph / rateParam / per-process / gmN values, negative r, toy-like bb_gobs != 0, and points
//! placed on the BB-lite pinning transition (bisection in r of x_pin - x_int for each zero-count bin) +- offsets.
use combine_fit::krylov;
use combine_fit::Model;
use nalgebra::DMatrix;
use std::collections::BTreeMap;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545F4914F6CDD1D)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn u(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.next()
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.next().max(1e-300), self.next());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

fn scale_of(model: &Model, k: usize, x: f64) -> f64 {
    let (lo, hi) = model.bounds[k];
    let span = if lo.is_finite() && hi.is_finite() { (hi - lo).min(1.0) } else { 1.0 };
    // near a lower bound of 0 (rateParam / POI / Poisson yields) the NLL has a pole: scale with |x|
    if k >= model.n_lnn && lo >= 0.0 { return x.abs().max(1e-3); }
    x.abs().max(span).max(1e-3)
}

/// Bin states: (pinned zero-count BB bin?, x_pin - x_int) per bin
fn pin_state(model: &Model, p: &[f64]) -> Vec<(bool, f64)> {
    let nu_c = model.cell_coeffs(p);
    let nu_b = model.sum_by_bin(model.cell_yields(p).into_iter());
    let t = model.mc_error(&nu_c);
    (0..model.bins.len())
        .map(|j| {
            if model.bb[j] && model.bb_frozen[j].is_none() && !model.channel_mask[j] && model.n_obs[j] == 0.0 && t[j] > 0.0 {
                let s = -nu_b[j] / t[j] - (model.bb_gobs[j] - t[j]);
                (s > 0.0, s)
            } else {
                (false, f64::NAN)
            }
        })
        .collect()
}

#[derive(Default, Clone)]
struct Stat {
    n: usize,
    worst: f64,
    worst_where: String,
    kinks: usize,
    kink_fail: usize,
    over_1e4: usize,
}
impl Stat {
    fn add(&mut self, e: f64, wh: &str) {
        self.n += 1;
        if e > 1e-4 {
            self.over_1e4 += 1;
        }
        if e > self.worst || self.worst.is_nan() {
            self.worst = e;
            self.worst_where = wh.to_string();
        }
    }
}

fn rich_central(f: &dyn Fn(f64) -> f64, h: f64) -> f64 {
    let d = |h: f64| (f(h) - f(-h)) / (2.0 * h);
    (4.0 * d(h / 2.0) - d(h)) / 3.0
}
fn rich_fwd(f: &dyn Fn(f64) -> f64, h: f64, f0: f64) -> f64 {
    let d = |h: f64| (f(h) - f0) / h;
    2.0 * d(h / 2.0) - d(h)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let index = std::fs::read_to_string(&args[1]).expect("index");
    let npts: usize = args[2].parse().unwrap();
    let mut rng = Rng(args[3].parse::<u64>().unwrap() | 1);
    let only = args.get(4).cloned();
    let mut stats: BTreeMap<String, Stat> = BTreeMap::new();
    let mut fails: Vec<String> = Vec::new();
    let mut qlines: Vec<String> = Vec::new();
    for line in index.lines() {
        let mut it = line.split_whitespace();
        let (Some(dir), Some(tags)) = (it.next(), it.next()) else { continue };
        if let Some(o) = &only {
            if !dir.contains(o.as_str()) {
                continue;
            }
        }
        let card = format!("{dir}/card.txt");
        let base_model = match combine_fit::load(&card, "125", &combine_fit::quiet) {
            Ok((_c, m)) => m,
            Err(e) => {
                println!("LOAD FAIL {card}: {e}");
                continue;
            }
        };
        let n = base_model.names.len();
        let poi = base_model.primary_poi();
        let morph_params: Vec<usize> = base_model.templates.iter().flat_map(|t| t.morphs.iter().map(|m| m.param)).collect();
        for ip in 0..npts {
            let mut model = base_model.clone();
            let toy_g = ip % 3 == 2;
            if toy_g {
                for j in 0..model.bins.len() {
                    if model.bb[j] {
                        model.bb_gobs[j] = rng.normal();
                    }
                }
            }
            let mut p = model.initial.clone();
            for k in 0..n {
                if model.constant.contains(&k) {
                    continue;
                }
                let (lo, hi) = model.bounds[k];
                let mut v = if k < model.n_lnn {
                    match ip % 4 {
                        0 => rng.u(-0.02, 0.02),
                        1 => (if rng.next() < 0.5 { 1.0 } else { -1.0 }) * rng.u(0.97, 1.03),
                        _ => 1.5 * rng.normal(),
                    }
                } else if k < model.n_lnn + model.n_rp {
                    if rng.next() < 0.2 { lo.max(0.0) + rng.u(0.0, 1e-3) } else { rng.u(lo.max(0.0), hi.min(3.0)) }
                } else if k == poi {
                    rng.u(-1.5, 3.0)
                } else {
                    p[k] + 0.5 * rng.normal() * scale_of(&model, k, p[k])
                };
                if morph_params.contains(&k) {
                    v = match ip % 4 {
                        1 => (if rng.next() < 0.5 { 1.0 } else { -1.0 }) * rng.u(0.97, 1.03),
                        _ => 1.3 * rng.normal(),
                    };
                }
                if let Some(cs) = model.cell_stats.iter().find(|s| s.param == k) {
                    v = match cs.poisson {
                        Some(nn) => (nn * rng.u(0.5, 1.5)).max(1e-3),
                        None => rng.normal(),
                    };
                }
                if model.poisson.contains(&k) {
                    v = (model.initial[k] * rng.u(0.3, 2.0)).max(0.05);
                }
                p[k] = v.clamp(lo, hi);
            }
            // place on a pinning transition for 1/3 of the points (bisection along r)
            let mut place_tag = String::new();
            if ip % 3 == 1 {
                let st0 = pin_state(&model, &p);
                'outer: for j in 0..model.bins.len() {
                    if st0[j].1.is_nan() {
                        continue;
                    }
                    let s_at = |r: f64| {
                        let mut q = p.clone();
                        q[poi] = r;
                        pin_state(&model, &q)[j].1
                    };
                    let (mut a, mut b) = (-1.5, 3.0);
                    let (sa, sb) = (s_at(a), s_at(b));
                    if !(sa.is_finite() && sb.is_finite()) || sa.signum() == sb.signum() {
                        continue;
                    }
                    for _ in 0..80 {
                        let m = 0.5 * (a + b);
                        if s_at(m).signum() == sa.signum() { a = m } else { b = m }
                    }
                    let off = [0.0, 1e-7, -1e-7, 1e-3, -1e-3][(ip / 3) % 5];
                    p[poi] = 0.5 * (a + b) + off;
                    place_tag = format!("transition(bin{j},off{off:e})");
                    break 'outer;
                }
            }
            let (f0, g0) = model.nll_and_grad(&p);
            if !f0.is_finite() {
                stats.entry("skipped_infinite".into()).or_default().add(0.0, "");
                continue;
            }
            let pins = pin_state(&model, &p);
            let n_pinned = pins.iter().filter(|s| s.0).count();
            let near = pins.iter().filter(|s| s.1.is_finite() && s.1.abs() < 1e-2).count();
            let nu_b = model.sum_by_bin(model.cell_yields(&p).into_iter());
            let negyield = nu_b.iter().any(|&v| v < 0.0);
            let mut ptags: Vec<String> = tags.split(',').map(|s| s.to_string()).collect();
            ptags.sort();
            ptags.dedup();
            ptags.push("ALL".into());
            if n_pinned > 0 { ptags.push("pt:pinned".into()); }
            if near > 0 { ptags.push("pt:near_transition".into()); }
            if !place_tag.is_empty() { ptags.push("pt:placed_on_transition".into()); }
            if negyield { ptags.push("pt:neg_bin_yield".into()); }
            if toy_g { ptags.push("pt:bb_gobs_nonzero".into()); }
            if (0..model.n_lnn).any(|k| p[k].abs() < 0.02) && tags.contains("asym") { ptags.push("pt:asym_lnN_near0".into()); }
            if morph_params.iter().any(|&k| p[k].abs() > 1.0) { ptags.push("pt:morph_outside1".into()); }
            if morph_params.iter().any(|&k| (p[k].abs() - 1.0).abs() < 0.03) { ptags.push("pt:morph_near1".into()); }
            let wh0 = format!("{dir} pt{ip} {place_tag}");

            // (D) two implementations
            let dd = krylov::directional_decomposition(&model, &p, &vec![0.0; n]);
            let mut ed = ((dd.nll - f0) / f0.abs().max(1.0)).abs();
            for k in 0..n {
                ed = ed.max((dd.grad[k] - g0[k]).abs() / g0[k].abs().max(1e-3));
            }
            for t in &ptags {
                stats.entry(format!("D {t}")).or_default().add(ed, &wh0);
            }
            if ed > 1e-8 {
                fails.push(format!("D mismatch {ed:.3e} at {wh0}: nll {f0} vs {}", dd.nll));
            }

            // (G) gradient vs FD of nll
            let mut eg_max: f64 = 0.0;
            let mut eg_where = String::new();
            for k in 0..n {
                if model.constant.contains(&k) {
                    continue;
                }
                let h = 1e-4 * scale_of(&model, k, p[k]);
                let fk = |d: f64| {
                    let mut q = p.clone();
                    q[k] += d;
                    model.nll(&q)
                };
                let c1 = rich_central(&fk, h);
                let c2 = rich_central(&fk, h / 8.0);
                let tol = 1e-6 * (1.0 + c1.abs());
                if !c1.is_finite() || !c2.is_finite() {
                    // domain wall nearby: one-sided on the finite side
                    let fw = rich_fwd(&fk, h / 8.0, f0);
                    let bw = -rich_fwd(&|d| fk(-d), h / 8.0, f0);
                    let ok_side = [fw, bw].iter().filter(|v| v.is_finite()).map(|v| (g0[k] - v).abs() / (1.0 + v.abs())).fold(f64::INFINITY, f64::min);
                    let e = if ok_side.is_finite() { ok_side } else { 0.0 };
                    eg_max = eg_max.max(e);
                    continue;
                }
                if (c1 - c2).abs() > 100.0 * tol {
                    // kink: subgradient check with one-sided derivatives
                    let fw = rich_fwd(&fk, h / 64.0, f0);
                    let bw = -rich_fwd(&|d| fk(-d), h / 64.0, f0);
                    let (lo, hi) = (fw.min(bw), fw.max(bw));
                    let slack = 1e-5 * (1.0 + hi.abs());
                    for t in &ptags {
                        stats.entry(format!("G {t}")).or_default().kinks += 1;
                    }
                    if g0[k] < lo - slack || g0[k] > hi + slack {
                        for t in &ptags {
                            stats.entry(format!("G {t}")).or_default().kink_fail += 1;
                        }
                        fails.push(format!("G kink NOT subgradient {wh0} d/d{}: analytic {:+.9e} one-sided [{:+.9e}, {:+.9e}]", model.names[k], g0[k], bw, fw));
                    }
                    continue;
                }
                let e = (g0[k] - c2).abs() / (1.0 + c2.abs());
                if e > eg_max {
                    eg_max = e;
                    eg_where = format!("d/d{} analytic {:+.10e} fd {:+.10e}", model.names[k], g0[k], c2);
                }
            }
            for t in &ptags {
                stats.entry(format!("G {t}")).or_default().add(eg_max, &format!("{wh0} {eg_where}"));
            }
            if eg_max > 1e-5 {
                fails.push(format!("G {eg_max:.3e} {wh0} {eg_where}"));
            }
            if eg_max > 1e-3 {
                fails.push(format!("   point {:?} bb_gobs {:?}", p, model.bb_gobs));
            }

            // (H) hvp vs FD of gradient along random v
            let mut v = vec![0.0; n];
            for k in 0..n {
                if !model.constant.contains(&k) {
                    v[k] = rng.normal() * scale_of(&model, k, p[k]).min(10.0);
                }
            }
            let hv = krylov::hvp(&model, &p, &v);
            let eps = 1e-5;
            let gal = |d: f64| {
                let q: Vec<f64> = (0..n).map(|k| p[k] + d * v[k]).collect();
                model.nll_and_grad(&q)
            };
            let fd = |e: f64| -> Option<Vec<f64>> {
                let (fu, gu) = gal(e);
                let (fdn, gd) = gal(-e);
                if !fu.is_finite() || !fdn.is_finite() {
                    return None;
                }
                Some((0..n).map(|k| (gu[k] - gd[k]) / (2.0 * e)).collect())
            };
            let rich = |e: f64| -> Option<Vec<f64>> {
                let (a, b) = (fd(e)?, fd(e / 2.0)?);
                Some((0..n).map(|k| (4.0 * b[k] - a[k]) / 3.0).collect())
            };
            let norm = |a: &[f64]| a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            let diff = |a: &[f64], b: &[f64]| (0..n).fold(0.0_f64, |m, k| m.max((a[k] - b[k]).abs())) / norm(b).max(1e-9);
            match (rich(eps), rich(eps / 16.0)) {
                (Some(r1), Some(r2)) => {
                    let smooth = diff(&r1, &r2) < 1e-5;
                    if smooth {
                        let e = diff(&hv, &r2);
                        for t in &ptags {
                            stats.entry(format!("H {t}")).or_default().add(e, &wh0);
                        }
                        if e > 1e-4 {
                            let kw = (0..n).max_by(|&a, &b| (hv[a] - r2[a]).abs().total_cmp(&(hv[b] - r2[b]).abs())).unwrap();
                            fails.push(format!("H {e:.3e} {wh0} worst comp {}: hvp {:+.9e} fd {:+.9e}", model.names[kw], hv[kw], r2[kw]));
                        }
                    } else {
                        // kink in the gradient along v: one-sided directional derivatives
                        let one = |s: f64| -> Vec<f64> {
                            let e = s * eps / 64.0;
                            let (_, g1) = gal(e);
                            let (_, g2) = gal(2.0 * e);
                            (0..n).map(|k| (2.0 * (g1[k] - g0[k]) / e) - (g2[k] - g0[k]) / (2.0 * e) ).collect()
                        };
                        let (fw, bw) = (one(1.0), one(-1.0));
                        let e = diff(&hv, &fw).min(diff(&hv, &bw));
                        for t in &ptags {
                            let s = stats.entry(format!("H {t}")).or_default();
                            s.kinks += 1;
                            if e > 1e-3 {
                                s.kink_fail += 1;
                            }
                        }
                        if e > 1e-3 {
                            fails.push(format!("H kink mismatch {e:.3e} {wh0}: hvp matches neither one-sided derivative (fw-bw diff {:.3e})", diff(&fw, &bw)));
                        }
                    }
                }
                _ => {
                    stats.entry("H skipped_wall".into()).or_default().add(0.0, "");
                }
            }
        }
        // (Q) at the fit minimum
        let model = &base_model;
        if let Ok(res) = combine_fit::fit(model, &[], None, &combine_fit::quiet) {
            let p = res.point.clone();
            let free: Vec<usize> = (0..n).filter(|k| !model.constant.contains(k)).collect();
            let held: Vec<bool> = free.iter().map(|&k| res.at_bound.contains(&model.names[k])).collect();
            let nf = free.len();
            let mut hfd = DMatrix::zeros(nf, nf);
            for (a, &k) in free.iter().enumerate() {
                let h = 1e-5 * scale_of(model, k, p[k]);
                let (lo, hi) = model.bounds[k];
                let g = |d: f64| {
                    let mut q = p.clone();
                    q[k] += d;
                    model.nll_and_grad(&q).1
                };
                let col: Vec<f64> = if p[k] - h < lo {
                    let (g1, g2, g0) = (g(h), g(2.0 * h), g(0.0));
                    (0..n).map(|i| (4.0 * g1[i] - g2[i] - 3.0 * g0[i]) / (2.0 * h)).collect()
                } else if p[k] + h > hi {
                    let (g1, g2, g0) = (g(-h), g(-2.0 * h), g(0.0));
                    (0..n).map(|i| -(4.0 * g1[i] - g2[i] - 3.0 * g0[i]) / (2.0 * h)).collect()
                } else {
                    let (gu, gd) = (g(h), g(-h));
                    (0..n).map(|i| (gu[i] - gd[i]) / (2.0 * h)).collect()
                };
                for (b, &kk) in free.iter().enumerate() {
                    hfd[(b, a)] = col[kk];
                }
            }
            let hfd = (&hfd + hfd.transpose()) * 0.5;
            let diag = krylov::hessian_diag(model, &p);
            let mut worst_diag: f64 = 0.0;
            for (a, &k) in free.iter().enumerate() {
                worst_diag = worst_diag.max((diag[k] - hfd[(a, a)]).abs() / hfd[(a, a)].abs().max(1e-9));
            }
            let fidx: Vec<usize> = (0..nf).filter(|&a| !held[a]).collect();
            let hsub = DMatrix::from_fn(fidx.len(), fidx.len(), |r, c| hfd[(fidx[r], fidx[c])]);
            let pos = free.iter().position(|&k| k == poi);
            let sig_fd = hsub.clone().try_inverse().and_then(|inv| {
                let pr = fidx.iter().position(|&a| Some(a) == pos)?;
                Some(inv[(pr, pr)].sqrt())
            });
            let sig_fit = res.names.iter().position(|nm| *nm == model.names[poi]).map(|i| res.errors[i]);
            let fixed_held: Vec<usize> = free.iter().zip(&held).filter(|(_, &h)| h).map(|(&k, _)| k).collect();
            let sig_kry = krylov::poi_covariance_matrix_free(model, &p, &[], &[poi], 1e-10).map(|c| c[(0, 0)].sqrt());
            let sig_kry_held = krylov::poi_covariance_matrix_free(model, &p, &fixed_held, &[poi], 1e-10).map(|c| c[(0, 0)].sqrt());
            let warn = model.warnings(&p).len();
            qlines.push(format!(
                "Q {dir} [{tags}] conv={} at_bound={:?} pinned_warn={warn} | sigma_r: FD-free-block {:?}  fit {:?}  krylov(all) {:?}  krylov(held fixed) {:?} | hessian_diag worst rel dev from FD diag {:.3e}",
                res.converged, res.at_bound, sig_fd, sig_fit, sig_kry.ok(), sig_kry_held.ok(), worst_diag
            ));
        } else {
            qlines.push(format!("Q {dir} fit error"));
        }
    }
    println!("=== worst relative error per (check, class); n = points; >1e-4 = count; kinks = FD kink detections, kink_fail = analytic not a subgradient / hvp matches no side ===");
    for (k, s) in &stats {
        println!("{k:<40} n={:<5} worst={:.3e} >1e-4={:<4} kinks={:<4} kink_fail={:<3} @ {}", s.n, s.worst, s.over_1e4, s.kinks, s.kink_fail, s.worst_where);
    }
    println!("=== failures ({}) ===", fails.len());
    for f in fails.iter().take(80) {
        println!("{f}");
    }
    println!("=== at the fit minimum ===");
    for q in &qlines {
        println!("{q}");
    }
}
