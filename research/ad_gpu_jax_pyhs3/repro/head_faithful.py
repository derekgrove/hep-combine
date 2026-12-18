"""Rewrite hep-combine's AsymPow normsys modifiers into exact, branch-free generic_function
normalisation factors (abs/exp only) and compare pyhs3 vs hep-combine dNLL."""
import sys, json
import numpy as np
import jax; jax.config.update("jax_enable_x64", True)
import sys as _s; _s.path.insert(0, '/private/tmp/claude-501/s/651744258476/scratchpad/ext/pyhs3_head'); import pyhs3
path, hcfile = sys.argv[1], sys.argv[2]
d = json.load(open(path))
funcs = d.setdefault("functions", [])
fnames = set()
def add(f):
    if f["name"] not in fnames:
        fnames.add(f["name"]); funcs.append(f)
still_constrained, moved = set(), set()
for dist in d["distributions"]:
    if dist["type"] != "histfactory_dist": continue
    for s in dist["samples"]:
        keep, terms = [], []
        for m in s["modifiers"]:
            if m["type"] == "staterror": m.pop("data", None)
            if m["type"] == "normsys" and m.get("interpolation") == "AsymPow":
                th = m["parameter"]; a = 0.5*(m["data"]["log_hi"] + m["data"]["log_lo"]); h = 0.5*(m["data"]["log_hi"] - m["data"]["log_lo"])
                add({"name": f"clamp2_{th}", "type": "generic_function", "expression": f"0.5*(abs(2*{th}+1)-abs(2*{th}-1))"})
                add({"name": f"smooth_{th}", "type": "generic_function", "expression": f"0.125*clamp2_{th}*(clamp2_{th}*clamp2_{th}*(3*clamp2_{th}*clamp2_{th}-10)+15)"})
                terms.append(f"{th}*({a!r}+({h!r})*smooth_{th})")
                moved.add(th)
            else:
                keep.append(m)
                if m["type"] in ("normsys", "histosys"): still_constrained.add(m["parameter"])
        if terms:
            fn = f"lognorm_{dist['name']}_{s['name']}"
            add({"name": fn, "type": "generic_function", "expression": "exp(" + "+".join(terms) + ")"})
            keep.append({"name": fn, "type": "normfactor", "parameter": fn})
        s["modifiers"] = keep
# explicit unit-Gaussian constraints for nuisances that lost their implied normsys constraint
pp = d["parameter_points"][0]["parameters"]
have = {p["name"] for p in pp}
aux = d["likelihoods"][0].setdefault("aux_distributions", [])
for th in sorted(moved - still_constrained):
    if f"{th}_obs" not in have: pp.append({"name": f"{th}_obs", "value": 0.0, "const": True})
    d["distributions"].append({"name": f"constr_{th}", "type": "gaussian_dist", "x": f"{th}_obs", "mean": th, "sigma": 1.0})
    aux.append(f"constr_{th}")
json.dump(d, open(path.replace(".hs3.json", ".faithful.json"), "w"), indent=1)
ws = pyhs3.Workspace(**d)
model = ws.model(ws.analyses[0], progress=False)
jg = pyhs3.jaxify(-model.log_prob)
free, data = dict(model.free_params), model.data
def ev(over):
    p = dict(free); p.update(over)
    return float(np.asarray(jg(**data, **p)).ravel()[0])
f0 = ev({})
print(f"functions emitted: {len(funcs)}; explicit constraints added: {len(moved - still_constrained)}; free params {len(free)}")
print(f"{'point':<58} {'hep-combine dNLL':>17} {'pyhs3 dNLL':>17} {'diff':>11}")
worst = 0.0
for l in open(hcfile):
    if " dnll " not in l: continue
    spec, _, v = l.split()
    over = {k: float(x) for k, x in (kv.split('=') for kv in spec.split(','))}
    dn = ev(over) - f0; worst = max(worst, abs(dn - float(v)))
    print(f"{spec:<58} {float(v):>17.9f} {dn:>17.9f} {dn-float(v):>11.2e}")
print(f"max |diff| = {worst:.3e}")
