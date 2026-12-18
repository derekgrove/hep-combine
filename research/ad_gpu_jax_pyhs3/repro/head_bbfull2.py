"""quick_demo WITH autoMCStats: exact AsymPow rewrite, then profile pyhs3's explicit staterror gammas
and compare dNLL with hep-combine's analytically profiled Barlow-Beeston-lite."""
import sys, json
import numpy as np
import jax, jax.numpy as jnp; jax.config.update("jax_enable_x64", True)
import sys as _s; _s.path.insert(0, '/private/tmp/claude-501/s/651744258476/scratchpad/ext/pyhs3_head'); import pyhs3
from scipy.optimize import minimize
path, hcfile = sys.argv[1], sys.argv[2]
d = json.load(open(path))
funcs = d.setdefault("functions", []); fnames = set()
def add(f):
    if f["name"] not in fnames: fnames.add(f["name"]); funcs.append(f)
still, moved = set(), set()
for dist in d["distributions"]:
    if dist["type"] != "histfactory_dist": continue
    for s in dist["samples"]:
        keep, terms = [], []
        for m in s["modifiers"]:
            if m["type"] == "staterror": m.pop("data", None)
            if m["type"] == "normsys" and m.get("interpolation") == "AsymPow":
                th = m["parameter"]; a = 0.5*(m["data"]["log_hi"]+m["data"]["log_lo"]); h = 0.5*(m["data"]["log_hi"]-m["data"]["log_lo"])
                add({"name": f"clamp2_{th}", "type": "generic_function", "expression": f"0.5*(abs(2*{th}+1)-abs(2*{th}-1))"})
                add({"name": f"smooth_{th}", "type": "generic_function", "expression": f"0.125*clamp2_{th}*(clamp2_{th}*clamp2_{th}*(3*clamp2_{th}*clamp2_{th}-10)+15)"})
                terms.append(f"{th}*({a!r}+({h!r})*smooth_{th})"); moved.add(th)
            else:
                keep.append(m)
                if m["type"] in ("normsys", "histosys"): still.add(m["parameter"])
        if terms:
            fn = f"lognorm_{dist['name']}_{s['name']}"
            add({"name": fn, "type": "generic_function", "expression": "exp(" + "+".join(terms) + ")"})
            keep.append({"name": fn, "type": "normfactor", "parameter": fn})
        s["modifiers"] = keep
pp = d["parameter_points"][0]["parameters"]; have = {p["name"] for p in pp}
aux = d["likelihoods"][0].setdefault("aux_distributions", [])
for th in sorted(moved - still):
    if f"{th}_obs" not in have: pp.append({"name": f"{th}_obs", "value": 0.0, "const": True})
    d["distributions"].append({"name": f"constr_{th}", "type": "gaussian_dist", "x": f"{th}_obs", "mean": th, "sigma": 1.0})
    aux.append(f"constr_{th}")
# --- BB-FULL encoding: per-sample Gaussian gammas (profile == Combine's analytic BB-lite)
dom = d["domains"][0]["axes"]
for dist in d["distributions"]:
    if dist["type"] != "histfactory_dist": continue
    nb = dist["axes"][0]["nbins"]
    dist["barlow_beeston_method"] = "full"
    for s in dist["samples"]:
        errs = s["data"]["errors"]
        for m in s["modifiers"]:
            for k in ("interpolation", "combine_morph", "combine_role", "bins", "combine_gmn", "combine_cell_stat"): m.pop(k, None)
            if m["type"] == "staterror":
                names = [f"gamma_{dist['name']}_{s['name']}_bin{i}" for i in range(nb)]
                m["name"] = f"staterror_{dist['name']}_{s['name']}"
                m["parameters"] = names; m["constraint"] = "Gauss"; m["data"] = {"uncertainties": errs}
                for g in names:
                    dom.append({"name": g, "min": 1e-3, "max": 10.0}); pp.append({"name": g, "value": 1.0})
# --- split-sample trick: move additive histosys deltas to a zero-nominal twin sample so the
# multiplicative gamma acts on the NOMINAL template only (Combine: MC error scales with the process
# normalisation, not with the morphed bin content).
import copy as _copy
for dist in d["distributions"]:
    if dist["type"] != "histfactory_dist": continue
    extra = []
    for s in dist["samples"]:
        hs = [m for m in s["modifiers"] if m["type"] == "histosys"]
        if not hs or not any(m["type"] == "staterror" for m in s["modifiers"]): continue
        nom = s["data"]["contents"]
        twin = {"name": s["name"] + "__shape", "data": {"contents": [0.0]*len(nom), "errors": [0.0]*len(nom)}, "modifiers": []}
        for m in s["modifiers"]:
            if m["type"] == "histosys":
                mm = _copy.deepcopy(m)
                mm["data"]["hi"]["contents"] = [h - n for h, n in zip(m["data"]["hi"]["contents"], nom)]
                mm["data"]["lo"]["contents"] = [l - n for l, n in zip(m["data"]["lo"]["contents"], nom)]
                twin["modifiers"].append(mm)
            elif m["type"] != "staterror":
                twin["modifiers"].append(_copy.deepcopy(m))
        s["modifiers"] = [m for m in s["modifiers"] if m["type"] != "histosys"]
        extra.append(twin)
    dist["samples"].extend(extra)
    print(f"  {dist['name']}: added {len(extra)} zero-nominal shape twin sample(s)")
ws = pyhs3.Workspace(**d)
model = ws.model(ws.analyses[0], progress=False)
jg = pyhs3.jaxify(-model.log_prob)
free, data = dict(model.free_params), model.data
gam = sorted(k for k in free if k.startswith("gamma_"))
print(f"free params {len(free)}  of which staterror gammas {len(gam)}  e.g. {gam[:2]}")
def make(over):
    p = dict(free); p.update(over)
    fixed = {k: v for k, v in p.items() if k not in gam}
    shapes = [np.shape(p[k]) for k in gam]
    def f(g):
        kw = {k: jnp.reshape(g[i], shapes[i]) for i, k in enumerate(gam)}
        out = jg(**data, **fixed, **kw)
        out = out[0] if isinstance(out, (tuple, list)) else out
        return jnp.ravel(out)[0]
    return f
def ev(over, profile=True):
    f = make(over); g0 = np.ones(len(gam))
    if not profile: return float(f(jnp.asarray(g0)))
    vg = jax.jit(jax.value_and_grad(f))
    r = minimize(lambda g: tuple(np.asarray(x, dtype=float) for x in vg(jnp.asarray(g))), g0, jac=True,
                 method="L-BFGS-B", bounds=[(1e-3, 10.0)]*len(gam), options=dict(ftol=1e-15, gtol=1e-11, maxiter=2000))
    return float(r.fun)
f0p, f0n = ev({}), ev({}, False)
print(f"{'point':<52} {'hep-combine':>14} {'pyhs3 profiled':>15} {'diff':>10} {'pyhs3 gamma=1':>14} {'diff':>10}")
w1 = w2 = 0.0
for l in open(hcfile):
    if " dnll " not in l: continue
    spec, _, v = l.split(); v = float(v)
    over = {k: float(x) for k, x in (kv.split('=') for kv in spec.split(','))}
    a, b = ev(over) - f0p, ev(over, False) - f0n
    w1, w2 = max(w1, abs(a-v)), max(w2, abs(b-v))
    print(f"{spec:<52} {v:>14.8f} {a:>15.8f} {a-v:>10.2e} {b:>14.8f} {b-v:>10.2e}")
print(f"max |diff|: profiled gammas {w1:.3e}; gammas fixed at 1 {w2:.3e}")
