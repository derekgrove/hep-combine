"""T5 interop: compare a combine-fit likelihood with real pyhf 0.7.6 on the same pyhf JSON.

usage: python ext2_interop_pyhf_cmp.py <harness interop_nll> <pyhf.json> [--card CARD] [--poi-hi 50] [--fix-null]
           [--no-limits] [--points-nuis -2,-1,-0.5,0,0.5,1,2] [--points-poi 0,0.5,1,2,3]

Columns compared (each relative to that tool's own global minimum, so additive constants cancel):
  2dNLL_prof(p=v)  : profile likelihood, all other parameters minimised (pyhf: fixed_params fit; cf: conditional fit)
  2dNLL_fix(p=v)   : all other parameters at their initial values (only meaningful where cf has no BB-lite parameter)
For each point we report pyhf, cf(pyhf JSON imported), cf(datacard) if --card given.
Also global best fit, CLs (qtilde) at mu=1,2 and observed/expected upper limits (pyhf toms748 root finding).
The exported JSON's null (= infinite) bounds are replaced by --poi-hi (upper) / -poi-hi (lower) because the pyhf schema
rejects null (finding interop-1); combine-fit is run on the SAME edited JSON.
"""
import json, subprocess, sys, math, os, tempfile
import numpy as np
import pyhf

args = sys.argv[1:]
harness, pj = args[0], args[1]
opt = {}
i = 2
while i < len(args):
    a = args[i]
    if a in ("--no-limits", "--fix-null"):
        opt[a] = True; i += 1
    else:
        opt[a] = args[i + 1]; i += 2
poi_hi = float(opt.get("--poi-hi", 50))
pts_n = [float(x) for x in opt.get("--points-nuis", "-2,-1,-0.5,0,0.5,1,2").split(",")]
pts_p = [float(x) for x in opt.get("--points-poi", "0,0.5,1,2,3").split(",")]

spec = json.load(open(pj))
for p in spec["measurements"][0]["config"].get("parameters", []):
    if "bounds" in p:
        p["bounds"] = [[(-poi_hi if b[0] is None else b[0]), (poi_hi if b[1] is None else b[1])] for b in p["bounds"]]
fixed_json = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
json.dump(spec, fixed_json); fixed_json.close()

pyhf.set_backend("numpy", pyhf.optimize.minuit_optimizer(tolerance=1e-7))
ws = pyhf.Workspace(spec)
model = ws.model(modifier_settings={"normsys": {"interpcode": "code4"}, "histosys": {"interpcode": "code4p"}})
data = ws.data(model)
cfg = model.config
poi = cfg.poi_name
init = np.asarray(cfg.suggested_init(), float)
bounds = cfg.suggested_bounds()
fixedp = cfg.suggested_fixed()


def py_twice_nll(pars):
    return float(-2.0 * model.logpdf(np.asarray(pars), data)[0])


def py_fit(fix=None):
    fp = list(fixedp); ip = init.copy()
    if fix:
        for name, v in fix.items():
            sl = cfg.par_slice(name)
            ip[sl] = v; fp[sl.start] = True
    best, tw = pyhf.infer.mle.fit(data, model, init_pars=ip.tolist(), par_bounds=bounds, fixed_params=fp,
                                  return_fitted_val=True)
    return np.asarray(best), float(tw)


def cf_run(inp, queries):
    r = subprocess.run([harness, inp], input="\n".join(queries) + "\n", capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        return [{"err": r.stderr[-400:]}] * len(queries)
    return [json.loads(l) for l in r.stdout.strip().splitlines()]


scalars = [n for n in cfg.par_order if cfg.param_set(n).n_parameters == 1
           and type(cfg.param_set(n)).__name__ != "constrained_by_poisson"]
mods = {}
for ch in spec["channels"]:
    for s in ch["samples"]:
        for m in s["modifiers"]:
            mods.setdefault(m["name"], set()).add(m["type"])
queries, labels = ["fit"], []
for n in scalars:
    ps = cfg.param_set(n)
    if n == poi:
        pts = pts_p
    elif not getattr(ps, "constrained", True):
        pts = [0.5, 0.8, 1.0, 1.2, 1.5, 2.0]  # unconstrained normfactor / shapefactor
    else:
        pts = pts_n
    lo, hi = bounds[cfg.par_slice(n).start]
    for v in [x for x in pts if lo <= x <= hi]:
        labels.append((n, v))
        queries.append(f"prof {n}={v}")
        queries.append(f"nll {n}={v}")
queries += ["cls 1", "cls 2"]
if "--no-limits" not in opt:
    queries.append("limits")
cf_j = cf_run(fixed_json.name, queries)
cf_c = cf_run(opt["--card"], queries) if "--card" in opt else None

out = {"input": pj, "card": opt.get("--card"), "poi_hi": poi_hi, "par_order": cfg.par_order, "modifiers": {k: sorted(v) for k, v in mods.items()}}
best, tw_min = py_fit()
out["pyhf_fit"] = {n: best[cfg.par_slice(n)].tolist() for n in cfg.par_order}
out["pyhf_twice_nll_min"] = tw_min


def cf_fit_dict(res):
    if res is None or "err" in res[0]:
        return res and res[0]
    return dict(zip(res[0]["names"], res[0]["point"]))


out["cf_json_fit"] = cf_fit_dict(cf_j)
out["cf_card_fit"] = cf_fit_dict(cf_c) if cf_c else None
cf_j_min = cf_j[0].get("nll")
cf_c_min = cf_c[0].get("nll") if cf_c else None
tw_init = py_twice_nll(init)
rows = []
qi = 1
cf_j_init = None
for (n, v) in labels:
    pp, tp = py_fit({n: v})
    pars = init.copy(); pars[cfg.par_slice(n)] = v
    row = {"param": n, "value": v,
           "pyhf_prof": tp - tw_min, "cf_json_prof": 2 * (cf_j[qi].get("nll", float("nan")) - cf_j_min),
           "pyhf_fix": py_twice_nll(pars) - tw_min, "cf_json_fix": 2 * (cf_j[qi + 1].get("nll", float("nan")) - cf_j_min)}
    if cf_c:
        row["cf_card_prof"] = 2 * (cf_c[qi].get("nll", float("nan")) - cf_c_min)
        row["cf_card_fix"] = 2 * (cf_c[qi + 1].get("nll", float("nan")) - cf_c_min)
    rows.append(row)
    qi += 2
out["rows"] = rows

# CLs at mu = 1, 2 (qtilde) and limits
cls_rows = []
for k, mu in enumerate([1.0, 2.0]):
    obs, exp = pyhf.infer.hypotest(mu, data, model, init_pars=init.tolist(), par_bounds=bounds, fixed_params=fixedp,
                                   test_stat="qtilde", return_expected_set=True)
    cls_rows.append({"mu": mu, "pyhf_obs": float(obs), "pyhf_exp": [float(e) for e in exp],
                     "cf_json": cf_j[qi + k], "cf_card": (cf_c[qi + k] if cf_c else None)})
out["cls"] = cls_rows
if "--no-limits" not in opt:
    try:
        o, e = pyhf.infer.intervals.upper_limits.upper_limit(data, model, scan=None, level=0.05,
                                                             init_pars=init.tolist(), par_bounds=bounds,
                                                             fixed_params=fixedp, test_stat="qtilde")
        out["limits"] = {"pyhf_obs": float(o), "pyhf_exp": [float(x) for x in e], "cf_json": cf_j[qi + 2],
                         "cf_card": (cf_c[qi + 2] if cf_c else None)}
    except Exception as ex:  # noqa
        out["limits"] = {"pyhf_err": repr(ex), "cf_json": cf_j[qi + 2], "cf_card": (cf_c[qi + 2] if cf_c else None)}

# compact print
print(f"== {os.path.basename(pj)}  card={opt.get('--card')}  pyhf par_order={cfg.par_order}")
print("fit:  pyhf", {k: [round(x, 5) for x in v] for k, v in out["pyhf_fit"].items()})
print("      cf(json)", {k: round(v, 5) for k, v in (out["cf_json_fit"] or {}).items()} if isinstance(out["cf_json_fit"], dict) else out["cf_json_fit"])
if cf_c:
    print("      cf(card)", {k: round(v, 5) for k, v in out["cf_card_fit"].items()} if isinstance(out["cf_card_fit"], dict) else out["cf_card_fit"])
print(f"{'param':>12} {'val':>5} | {'pyhf_prof':>10} {'cfJ_prof':>10} {'cfC_prof':>10} | {'pyhf_fix':>10} {'cfJ_fix':>10} {'cfC_fix':>10}")
for r in rows:
    print(f"{r['param']:>12} {r['value']:5.1f} | {r['pyhf_prof']:10.5f} {r['cf_json_prof']:10.5f} {r.get('cf_card_prof', float('nan')):10.5f} | "
          f"{r['pyhf_fix']:10.5f} {r['cf_json_fix']:10.5f} {r.get('cf_card_fix', float('nan')):10.5f}")
for c in cls_rows:
    print(f"CLs mu={c['mu']}: pyhf obs {c['pyhf_obs']:.6f} exp {[round(x, 6) for x in c['pyhf_exp']]}")
    print(f"           cf(json) {c['cf_json'].get('cls')} exp {c['cf_json'].get('expected')}")
    if c['cf_card']:
        print(f"           cf(card) {c['cf_card'].get('cls')} exp {c['cf_card'].get('expected')}")
if "limits" in out:
    print("limits:", json.dumps(out["limits"]))
json.dump(out, open(opt.get("--out", "/dev/null"), "w"), indent=1, default=str)
