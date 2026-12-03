//! Reviewer b3bnb: completion of the BranchAndBound soundness audit.
//!
//! usage:
//!   ext_b3bnb_main penalty                       step 1 (penalty consistency under `fixed` / constant)
//!   ext_b3bnb_main camp <family> <n> <seed0>     steps 2-4, 6 (differential campaign + guards)
//!   ext_b3bnb_main profile                       step 5 (profile_envelope_1d on counterexample A)
//!
//! Re-uses the verbatim helper copies of ext_b3b_common.rs (merge_fixed, evaluate_combo,
//! build_single_channel_relaxation, compute_constraint_shares; discrete.rs:993-1045, 1336-1469)
//! and re-implements the DFS of solve_branch_and_bound (discrete.rs:1473-1721) with three
//! optional guards. With all guards off the replica is checked against the library on every model.
#![allow(clippy::all)]

#[path = "ext_b3b_common.rs"]
mod common;
#[path = "ext_b3bnb_twoch.rs"]
mod twoch;
use common::*;

use std::collections::HashMap;
use std::time::Instant;

use combine_fit::discrete::{
    fit_discrete_with, profile_envelope_1d, DiscreteFitResult, DiscreteModel, EnvelopeStrategy,
};
use combine_fit::fit::Rng;
use combine_fit::parametric::{fit_parametric_with, ParametricChannel, ParametricFitOptions};

// ------------------------------------------------------------------------------------------
// Guarded replica of solve_branch_and_bound
// ------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
struct Guards {
    /// (a) assert bound <= achieved + tol at every leaf; on failure fall back to exhaustive
    assert_leaf: bool,
    /// (b) drop every non-target channel from a relaxation (removes private constraint terms of
    ///     masked BinnedTemplate channels, parametric.rs:1890-1934)
    drop_masked: bool,
    /// (c) number of extra random starts for every relaxation sub-fit
    ms: usize,
}

struct VarResult {
    fallback_lib: bool,
    guard_fired: bool,
    leaves: Vec<(Vec<usize>, f64, f64)>, // combo, pen_nll, leaf bound
    /// all option bounds: (group slot indices, local, lb, library-style converged)
    opt_bounds: Vec<(Vec<usize>, Vec<usize>, f64)>,
    fixed_lb: f64,
    n_relax_fits: usize,
    best_pen: f64,
    best_combo: Vec<usize>,
    secs: f64,
}

impl VarResult {
    fn leaf_bound(&self, combo: &[usize]) -> f64 {
        let mut groups: HashMap<Vec<usize>, Vec<(Vec<usize>, f64)>> = HashMap::new();
        for (s, l, b) in &self.opt_bounds {
            groups.entry(s.clone()).or_default().push((l.clone(), *b));
        }
        let mut tot = self.fixed_lb;
        for (s, opts) in &groups {
            let local: Vec<usize> = s.iter().map(|&i| combo[i]).collect();
            match opts.iter().find(|o| o.0 == local) {
                Some(o) => tot += o.1,
                None => return f64::NAN,
            }
        }
        tot
    }
}

fn relax_fit(
    relaxed: &combine_fit::parametric::ParametricModel,
    merged: &[(String, f64)],
    start_hint: Option<&[f64]>,
    opts: &ParametricFitOptions,
    ms: usize,
    seed: u64,
    n_fits: &mut usize,
) -> Result<(f64, bool), String> {
    // library logic (discrete.rs:1602-1613)
    let mut res = fit_parametric_with(relaxed, merged, None, opts, &combine_fit::quiet)?;
    *n_fits += 1;
    if let Some(h) = start_hint {
        let alt = fit_parametric_with(relaxed, merged, Some(h), opts, &combine_fit::quiet)?;
        *n_fits += 1;
        if alt.nll.is_finite() && (!res.nll.is_finite() || alt.nll < res.nll) {
            res = alt;
        }
    }
    let mut best = if res.converged && res.nll.is_finite() { res.nll } else { f64::INFINITY };
    let mut any_conv = res.converged && res.nll.is_finite();
    if ms > 0 {
        let mut rng = Rng::new(seed);
        for _ in 0..ms {
            let s = random_start(relaxed, &mut rng, 1.0);
            *n_fits += 1;
            if let Ok(f) = fit_parametric_with(relaxed, merged, Some(&s), opts, &combine_fit::quiet) {
                if f.converged && f.nll.is_finite() {
                    any_conv = true;
                    best = best.min(f.nll);
                }
            }
        }
    }
    Ok((if any_conv { best } else { f64::NEG_INFINITY }, any_conv))
}

fn bnb_guarded(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    opts: &ParametricFitOptions,
    g: Guards,
    seed: u64,
    exh: &DiscreteFitResult,
    exh_secs: f64,
) -> Result<VarResult, String> {
    let t0 = Instant::now();
    let start_hint: Option<&[f64]> = None;
    let mut out = VarResult {
        fallback_lib: false,
        guard_fired: false,
        leaves: Vec::new(),
        opt_bounds: Vec::new(),
        fixed_lb: 0.0,
        n_relax_fits: 0,
        best_pen: f64::INFINITY,
        best_combo: Vec::new(),
        secs: 0.0,
    };
    let use_exh = |out: &mut VarResult| {
        out.best_pen = exh.penalized_nll;
        out.best_combo = exh.best_combo.clone();
    };
    let (cs, fs) = compute_constraint_shares(model);
    let mut channel_slots: HashMap<usize, Vec<usize>> = HashMap::new();
    for (s, slot) in model.slots.iter().enumerate() {
        channel_slots.entry(slot.channel_idx).or_default().push(s);
    }
    let shrink = |m: &mut combine_fit::parametric::ParametricModel, target: usize| {
        if g.drop_masked {
            let ch = m.channels[target].clone();
            m.channels = vec![ch];
        }
    };
    let mut fixed_lb = 0.0;
    for (ci, ch) in model.base.channels.iter().enumerate() {
        if g.drop_masked && ch.is_masked() && matches!(ch, ParametricChannel::BinnedTemplate { .. }) {
            // (b) the private constraint terms of a base-masked template enter the full objective
            // once: give them exactly one stand-alone relaxation (channel kept masked).
            let (mut relaxed, unused) = build_single_channel_relaxation(&model.base, ci, &cs, &fs);
            shrink(&mut relaxed, ci);
            relaxed.channels[0].set_masked(true);
            // only the private-term parameters float (others have zero gradient in this piece)
            let mut unused = unused;
            if let ParametricChannel::BinnedTemplate { model: m, param_map, .. } = &relaxed.channels[0] {
                let mut keep: Vec<usize> = m.constraints.iter().map(|c| param_map[c.index]).collect();
                keep.extend(m.poisson.iter().map(|&k| param_map[k]));
                for fc in &m.formula_constraints {
                    keep.extend(fc.args.iter().map(|&k| param_map[k]));
                }
                for &p in param_map {
                    if !keep.contains(&p) && !unused.iter().any(|(n, _)| n == &relaxed.names[p]) {
                        unused.push((relaxed.names[p].clone(), relaxed.initial[p]));
                    }
                }
            }
            let merged = merge_fixed(fixed, &unused);
            let (lb, conv) = relax_fit(&relaxed, &merged, start_hint, opts, g.ms, seed ^ (ci as u64 * 7907), &mut out.n_relax_fits)?;
            if !conv {
                out.fallback_lib = true;
                use_exh(&mut out);
                out.secs = t0.elapsed().as_secs_f64() + exh_secs;
                return Ok(out);
            }
            fixed_lb += lb;
            continue;
        }
        if ch.is_masked() || channel_slots.contains_key(&ci) {
            continue;
        }
        let (mut relaxed, unused) = build_single_channel_relaxation(&model.base, ci, &cs, &fs);
        shrink(&mut relaxed, ci);
        let merged = merge_fixed(fixed, &unused);
        let (lb, conv) = relax_fit(&relaxed, &merged, start_hint, opts, g.ms, seed ^ (ci as u64 * 7919), &mut out.n_relax_fits)?;
        if !conv {
            out.fallback_lib = true;
            use_exh(&mut out);
            out.secs = t0.elapsed().as_secs_f64() + exh_secs;
            return Ok(out);
        }
        fixed_lb += lb;
    }
    out.fixed_lb = fixed_lb;
    let mask = model.constant_mask();
    struct G {
        slots: Vec<usize>,
        options: Vec<(Vec<usize>, f64)>,
        min_lb: f64,
        spread: f64,
    }
    let mut groups: Vec<G> = Vec::new();
    let mut chans: Vec<usize> = channel_slots.keys().copied().collect();
    chans.sort_unstable();
    for ci in chans {
        let slots = channel_slots[&ci].clone();
        let is_masked = model.base.channels[ci].is_masked();
        let mut locals: Vec<Vec<usize>> = vec![Vec::new()];
        for &s in &slots {
            let mut next = Vec::new();
            for p in &locals {
                for c in model.slots[s].active_indices() {
                    let mut r = p.clone();
                    r.push(c);
                    next.push(r);
                }
            }
            locals = next;
        }
        let mut options = Vec::new();
        for (li, local) in locals.into_iter().enumerate() {
            let mut pen = 0.0;
            for (&s, &c) in slots.iter().zip(&local) {
                pen += model.slots[s].penalty_for(c, &mask);
            }
            if is_masked {
                options.push((local, pen));
                continue;
            }
            let mut swapped = model.base.clone();
            if let Some(
                ParametricChannel::Unbinned { components, .. }
                | ParametricChannel::BinnedParametric { components, .. },
            ) = swapped.channels.get_mut(ci)
            {
                for (&s, &c) in slots.iter().zip(&local) {
                    let slot = &model.slots[s];
                    let cand = &slot.candidates[c];
                    components[slot.component_idx].pdf = cand.pdf.clone();
                    if let Some(yr) = &cand.yield_ref {
                        components[slot.component_idx].yield_ref = yr.clone();
                    }
                }
            }
            let (mut relaxed, unused) = build_single_channel_relaxation(&swapped, ci, &cs, &fs);
            shrink(&mut relaxed, ci);
            let merged = merge_fixed(fixed, &unused);
            let (nll, _conv) = relax_fit(
                &relaxed,
                &merged,
                start_hint,
                opts,
                g.ms,
                seed ^ ((ci as u64) << 20) ^ (li as u64 * 104729),
                &mut out.n_relax_fits,
            )?;
            options.push((local, if nll.is_finite() { nll + pen } else { f64::NEG_INFINITY }));
        }
        options.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let min_lb = options.first().map_or(f64::NEG_INFINITY, |o| o.1);
        let max_lb = options.iter().map(|o| o.1).filter(|v| v.is_finite()).fold(min_lb, f64::max);
        let spread = if min_lb.is_finite() && max_lb.is_finite() { (max_lb - min_lb).max(0.0) } else { 0.0 };
        for o in &options {
            out.opt_bounds.push((slots.clone(), o.0.clone(), o.1));
        }
        groups.push(G { slots, options, min_lb, spread });
    }
    groups.sort_by(|a, b| b.spread.total_cmp(&a.spread));
    let n = groups.len();
    let mut suffix = vec![0.0; n + 1];
    for d in (0..n).rev() {
        suffix[d] = suffix[d + 1] + groups[d].min_lb;
    }
    struct St<'a> {
        model: &'a DiscreteModel,
        fixed: &'a [(String, f64)],
        opts: &'a ParametricFitOptions,
        groups: &'a [G],
        suffix: &'a [f64],
        fixed_lb: f64,
        best_pen: f64,
        best_combo: Vec<usize>,
        best_point: Option<Vec<f64>>,
        leaves: Vec<(Vec<usize>, f64, f64)>,
        assert_leaf: bool,
        fired: bool,
    }
    fn dfs(st: &mut St, depth: usize, acc: f64, combo: &mut [usize]) -> Result<(), String> {
        if st.fired {
            return Ok(());
        }
        let lb = st.fixed_lb + acc + st.suffix[depth];
        if st.best_pen.is_finite() && lb.is_finite() && lb - BNB_PRUNE_SAFETY > st.best_pen {
            return Ok(());
        }
        if depth == st.groups.len() {
            let ev = evaluate_combo(st.model, combo, st.fixed, st.best_point.as_deref(), st.opts)?;
            if st.assert_leaf && ev.penalized_nll.is_finite() && lb.is_finite() && lb > ev.penalized_nll + BNB_PRUNE_SAFETY {
                st.fired = true;
            }
            if ev.penalized_nll.is_finite() && ev.penalized_nll < st.best_pen {
                st.best_pen = ev.penalized_nll;
                st.best_combo = combo.to_vec();
                st.best_point = Some(ev.fit.point.clone());
            }
            st.leaves.push((combo.to_vec(), ev.penalized_nll, lb));
            return Ok(());
        }
        let ng = st.groups[depth].options.len();
        for oi in 0..ng {
            let (local, olb) = st.groups[depth].options[oi].clone();
            let nlb = st.fixed_lb + acc + olb + st.suffix[depth + 1];
            if st.best_pen.is_finite() && nlb.is_finite() && nlb - BNB_PRUNE_SAFETY > st.best_pen {
                break;
            }
            let slots = st.groups[depth].slots.clone();
            for (&s, &c) in slots.iter().zip(&local) {
                combo[s] = c;
            }
            dfs(st, depth + 1, acc + olb, combo)?;
        }
        Ok(())
    }
    let mut st = St {
        model,
        fixed,
        opts,
        groups: &groups,
        suffix: &suffix,
        fixed_lb,
        best_pen: f64::INFINITY,
        best_combo: Vec::new(),
        best_point: None,
        leaves: Vec::new(),
        assert_leaf: g.assert_leaf,
        fired: false,
    };
    let mut combo = model.default_combo();
    dfs(&mut st, 0, 0.0, &mut combo)?;
    out.leaves = st.leaves;
    out.guard_fired = st.fired;
    out.best_pen = st.best_pen;
    out.best_combo = st.best_combo;
    out.secs = t0.elapsed().as_secs_f64();
    if st.fired {
        // fall back to Exhaustive (identical deterministic computation already done: reuse it)
        use_exh(&mut out);
        out.secs += exh_secs;
    }
    Ok(out)
}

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

fn camp(family: &str, n: usize, seed0: u64) {
    let opts = default_search_opts();
    println!("# label total A B exh_pen bnb_pen cd_pen d_bnb d_cd bnb_eval cd_eval n_inval_lib max_excess fid | a:pen,fired b:pen,inval c:pen,inval abc:pen | fits: lib_relax a b c abc | times exh bnb cd a b c abc | ms_detect_gap");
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
        let run = || -> Result<String, String> {
            let t = Instant::now();
            let exh = fit_discrete_with(&model, &g.fixed, None, &opts, EnvelopeStrategy::Exhaustive, &combine_fit::quiet)?;
            let t_exh = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let bnb = fit_discrete_with(&model, &g.fixed, None, &opts, EnvelopeStrategy::BranchAndBound, &combine_fit::quiet)?;
            let t_bnb = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let cd = fit_discrete_with(&model, &g.fixed, None, &opts, EnvelopeStrategy::CoordDescent, &combine_fit::quiet)?;
            let t_cd = t.elapsed().as_secs_f64();
            let v0 = bnb_guarded(&model, &g.fixed, &opts, Guards::default(), seed, &exh, t_exh)?;
            // fidelity: replica == library (winner and evaluated count)
            let fid = v0.fallback_lib
                || (v0.leaves.len() == bnb.candidates_evaluated && (v0.best_pen - bnb.penalized_nll).abs() <= 1e-9);
            let va = bnb_guarded(&model, &g.fixed, &opts, Guards { assert_leaf: true, ..Default::default() }, seed, &exh, t_exh)?;
            let vb = bnb_guarded(&model, &g.fixed, &opts, Guards { drop_masked: true, ..Default::default() }, seed, &exh, t_exh)?;
            let vc = bnb_guarded(&model, &g.fixed, &opts, Guards { ms: 3, ..Default::default() }, seed, &exh, t_exh)?;
            let vabc = bnb_guarded(&model, &g.fixed, &opts, Guards { assert_leaf: true, drop_masked: true, ms: 3 }, seed, &exh, t_exh)?;
            // trigger B detection: 8-start relaxations on the A-free (drop_masked) relaxation
            let vdet = bnb_guarded(&model, &g.fixed, &opts, Guards { drop_masked: true, ms: 8, ..Default::default() }, seed ^ 0xDE7, &exh, 0.0)?;
            let mut det_gap = 0.0_f64;
            for (s, l, b) in &vb.opt_bounds {
                if let Some(d) = vdet.opt_bounds.iter().find(|o| &o.0 == s && &o.1 == l) {
                    if b.is_finite() && d.2.is_finite() {
                        det_gap = det_gap.max(b - d.2);
                    }
                }
            }
            let trig_b = det_gap > 1e-4;
            let trig_a = g.count.is_some();
            // invalid bounds (library = v0) against exhaustive per-combo values
            let inval = |v: &VarResult| -> (usize, f64) {
                if v.fallback_lib {
                    return (0, f64::NAN);
                }
                let mut k = 0;
                let mut mx = f64::NEG_INFINITY;
                for (c, pen, _, _) in &exh.per_combo_nll {
                    let lb = v.leaf_bound(c);
                    if lb.is_finite() && pen.is_finite() {
                        mx = mx.max(lb - pen);
                        if lb > pen + 1e-6 {
                            k += 1;
                        }
                    }
                }
                (k, mx)
            };
            let (k0, mx0) = inval(&v0);
            let (kb, _) = inval(&vb);
            let (kc, _) = inval(&vc);
            let (kabc, _) = inval(&vabc);
            Ok(format!(
                "{} {} {} {} {:.6} {:.6} {:.6} {:+.3e} {:+.3e} {} {} {} {:.3e} {} | {:.6},{} {:.6},{} {:.6},{} {:.6},{},{} | fits {} {}+{} {}+{} {}+{} {}+{} | t {:.3} {:.3} {:.3} {:.3} {:.3} {:.3} {:.3} | {:.3e} e{} b{} c{}",
                g.label, total, trig_a as u8, trig_b as u8, exh.penalized_nll, bnb.penalized_nll, cd.penalized_nll,
                bnb.penalized_nll - exh.penalized_nll, cd.penalized_nll - exh.penalized_nll,
                bnb.candidates_evaluated, cd.candidates_evaluated, k0, mx0, fid as u8,
                va.best_pen, va.guard_fired as u8, vb.best_pen, kb, vc.best_pen, kc, vabc.best_pen, vabc.guard_fired as u8, kabc,
                v0.n_relax_fits,
                va.n_relax_fits, va.leaves.len() + if va.guard_fired { total } else { 0 },
                vb.n_relax_fits, vb.leaves.len(),
                vc.n_relax_fits, vc.leaves.len(),
                vabc.n_relax_fits, vabc.leaves.len() + if vabc.guard_fired { total } else { 0 },
                t_exh, t_bnb, t_cd, va.secs, vb.secs, vc.secs, vabc.secs, det_gap,
                fmt_combo(&exh.best_combo), fmt_combo(&bnb.best_combo), fmt_combo(&cd.best_combo)
            ))
        };
        match run() {
            Ok(s) => println!("{s} fixed={} count={:?}", g.fixed.len(), g.count),
            Err(e) => println!("{} ERROR {e}", g.label),
        }
    }
}

// ------------------------------------------------------------------------------------------
// Step 1: penalty consistency
// ------------------------------------------------------------------------------------------
fn penalty() {
    let opts = default_search_opts();
    let mut spec = ModelSpec { seed: 77, ..ModelSpec::default() };
    for (ci, cands) in [vec![Cand::Exp, Cand::Bern(3)], vec![Cand::Pow, Cand::Bern(2)], vec![Cand::Exp, Cand::Laurent(3)]].into_iter().enumerate() {
        spec.cats.push(CatSpec {
            n_bkg: 800.0 + 200.0 * ci as f64,
            truth: Truth::Hump { a: 1.0, b: 0.6, c: 0.2 },
            n_bins: 30,
            cands,
            bumps: vec![Bump { n: 20.0, mean: 125.0, sigma: 1.8 }],
            ..CatSpec::default()
        });
    }
    let base_model = build(&spec).unwrap().model;
    let name_b2 = "b2_c0_k1"; // 2nd free Bernstein coefficient of slot 0 candidate 1
    let name_la2 = "la2_c2_k1";
    for (label, how) in [("as built", 0), ("b2_c0_k1 + la2_c2_k1 frozen via `fixed`", 1), ("b2_c0_k1 + la2_c2_k1 made constant in base", 2)] {
        let mut model = base_model.clone();
        let mut fixed: Vec<(String, f64)> = Vec::new();
        if how == 1 {
            fixed.push((name_b2.into(), 0.3));
            fixed.push((name_la2.into(), 0.1));
        }
        if how == 2 {
            for nm in [name_b2, name_la2] {
                let i = model.base.index(nm).unwrap();
                model.base.initial[i] = if nm == name_b2 { 0.3 } else { 0.1 };
                model.base.constant.push(i);
            }
        }
        let mask = model.constant_mask();
        println!("=== {label}");
        for combo in model.enumerate_combinations() {
            let bound_pen: f64 = combo.iter().enumerate().map(|(s, &c)| model.slots[s].penalty_for(c, &mask)).sum();
            let (mat, inactive, mat_pen) = model.materialize(&combo).unwrap();
            let merged = merge_fixed(&fixed, &inactive);
            // floating shape params actually free in the full fit (what RooMultiPdf counts)
            let mut n_float = 0.0;
            for (s, &c) in combo.iter().enumerate() {
                for p in model.slots[s].candidates[c].pdf.active_params() {
                    let nm = &mat.names[p];
                    if !mat.constant.contains(&p) && !merged.iter().any(|(n, _)| n == nm) {
                        n_float += 1.0;
                    }
                }
            }
            println!(
                "  combo {} bound_pen={:.2} materialize_pen={:.2} equal={} free_shape_params_in_fit={} -> c*Nfloat={:.2}",
                fmt_combo(&combo), bound_pen, mat_pen, bound_pen == mat_pen, n_float, 0.5 * n_float
            );
        }
        let exh = fit_discrete_with(&model, &fixed, None, &opts, EnvelopeStrategy::Exhaustive, &combine_fit::quiet).unwrap();
        let bnb = fit_discrete_with(&model, &fixed, None, &opts, EnvelopeStrategy::BranchAndBound, &combine_fit::quiet).unwrap();
        let v0 = bnb_guarded(&model, &fixed, &opts, Guards::default(), 1, &exh, 0.0).unwrap();
        let mut worst = f64::NEG_INFINITY;
        for (c, pen, _, _) in &exh.per_combo_nll {
            worst = worst.max(v0.leaf_bound(c) - pen);
        }
        println!(
            "  exh winner {} pen_nll={:.6} penalty={:.2} | bnb winner {} pen_nll={:.6} evals {}/{} | max(bound - achieved) over combos = {:+.3e} | replica==lib {}",
            fmt_combo(&exh.best_combo), exh.penalized_nll, exh.penalty, fmt_combo(&bnb.best_combo), bnb.penalized_nll,
            bnb.candidates_evaluated, model.total_combinations(), worst,
            v0.leaves.len() == bnb.candidates_evaluated && (v0.best_pen - bnb.penalized_nll).abs() < 1e-9
        );
    }
}

// ------------------------------------------------------------------------------------------
// Step 5: profile_envelope_1d on counterexample A
// ------------------------------------------------------------------------------------------
fn profile() {
    let mut cfg = twoch::TwoCh::default();
    for kv in ["b_bumps=125:-160", "count=gmn1", "n_a=6", "dfa=0.05"] {
        cfg.apply(kv);
    }
    let model = cfg.build();
    println!("combos = {}", model.total_combinations());
    let pts: Vec<f64> = (0..=60).map(|i| -3.0 + 0.1 * i as f64).collect();
    for (name, strat) in [("Exhaustive", EnvelopeStrategy::Exhaustive), ("Auto", EnvelopeStrategy::Auto), ("BranchAndBound", EnvelopeStrategy::BranchAndBound)] {
        let t = Instant::now();
        let r = profile_envelope_1d(&model, "r", &pts, &[], strat, &combine_fit::quiet).unwrap();
        let ridx = model.base.index("r").unwrap();
        println!(
            "{name}: best r = {:.5} pen_nll = {:.6} combo {} evaluated {} | 68% {:?} | 95% {:?} | {:.2}s",
            r.best_fit.best_fit.point[ridx], r.best_fit.penalized_nll, fmt_combo(&r.best_fit.best_combo),
            r.best_fit.candidates_evaluated, r.interval_68, r.interval_95, t.elapsed().as_secs_f64()
        );
        let line: Vec<String> = r.points.iter().step_by(5).map(|p| format!("{:.1}:{:.3}{}", p.poi_val, p.delta_2nll, fmt_combo(&p.winning_combo))).collect();
        println!("   d2nll: {}", line.join(" "));
    }
}


// ------------------------------------------------------------------------------------------
// dump: decomposition check at the full-fit optimum of every combination
// ------------------------------------------------------------------------------------------
fn dump(family: &str, seed: u64) {
    let opts = default_search_opts();
    let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xB3B4);
    let g = gen(&mut rng, seed, family);
    let model = build_gen(&g).unwrap();
    println!("{} combos={} fixed={:?} count={:?}", g.label, model.total_combinations(), g.fixed, g.count);
    let exh = fit_discrete_with(&model, &g.fixed, None, &opts, EnvelopeStrategy::Exhaustive, &combine_fit::quiet).unwrap();
    let v0 = bnb_guarded(&model, &g.fixed, &opts, Guards::default(), seed, &exh, 0.0).unwrap();
    let (cs, fs) = compute_constraint_shares(&model);
    let mut channel_slots: HashMap<usize, Vec<usize>> = HashMap::new();
    for (s, slot) in model.slots.iter().enumerate() {
        channel_slots.entry(slot.channel_idx).or_default().push(s);
    }
    let mask = model.constant_mask();
    for (combo, pen, _raw, _) in &exh.per_combo_nll {
        let lb = v0.leaf_bound(combo);
        if !(lb > pen + 1e-6) {
            continue;
        }
        let ev = evaluate_combo(&model, combo, &g.fixed, None, &opts).unwrap();
        let theta = ev.fit.point.clone();
        let (mat, _, _) = model.materialize(combo).unwrap();
        let f_at = mat.nll(&theta);
        let mut sum_r = 0.0;
        let mut parts = Vec::new();
        let mut refit = 0.0;
        for (ci, ch) in model.base.channels.iter().enumerate() {
            if ch.is_masked() {
                continue;
            }
            let mut swapped = model.base.clone();
            let mut pen_c = 0.0;
            if let Some(slots) = channel_slots.get(&ci) {
                if let Some(
                    ParametricChannel::Unbinned { components, .. } | ParametricChannel::BinnedParametric { components, .. },
                ) = swapped.channels.get_mut(ci)
                {
                    for &s in slots {
                        let cand = &model.slots[s].candidates[combo[s]];
                        components[model.slots[s].component_idx].pdf = cand.pdf.clone();
                        if let Some(yr) = &cand.yield_ref {
                            components[model.slots[s].component_idx].yield_ref = yr.clone();
                        }
                        pen_c += model.slots[s].penalty_for(combo[s], &mask);
                    }
                }
            }
            let (relaxed, unused) = build_single_channel_relaxation(&swapped, ci, &cs, &fs);
            let merged = merge_fixed(&g.fixed, &unused);
            let mut th = theta.clone();
            for (n, v) in &merged {
                th[relaxed.index(n).unwrap()] = *v;
            }
            let r_at = relaxed.nll(&th);
            let f1 = fit_parametric_with(&relaxed, &merged, None, &opts, &combine_fit::quiet).unwrap();
            let f2 = fit_parametric_with(&relaxed, &merged, Some(&th), &opts, &combine_fit::quiet).unwrap();
            sum_r += r_at;
            refit += f1.nll.min(f2.nll) + pen_c;
            parts.push(format!("ch{ci}: R(theta*)={:.5} cold={:.5}{} from-theta*={:.5}{}", r_at, f1.nll, if f1.converged {""} else {"(nc)"}, f2.nll, if f2.converged {""} else {"(nc)"}));
        }
        println!(
            "combo {} achieved={:.6} bound={:.6} excess={:+.3e} | F(theta*)={:.6} sumR(theta*)={:.6} diff={:+.3e} | bound with min(cold, from-theta*) sub-fits={:.6}",
            fmt_combo(combo), pen, lb, lb - pen, f_at, sum_r, sum_r - f_at, refit
        );
        for p in parts {
            println!("    {p}");
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("penalty") => penalty(),
        Some("profile") => profile(),
        Some("dump") => dump(&a[2], a[3].parse().unwrap()),
        Some("camp") => camp(&a[2], a[3].parse().unwrap(), a[4].parse().unwrap()),
        _ => eprintln!("usage: penalty | profile | camp <family> <n> <seed0>"),
    }
}
