# Compare combine-fit morph dumps (morph.jsonl) with Combine th1fmorph / RooFit RooMomentMorph (root_morph.jsonl).
import json, sys, numpy as np
cf = []
for l in open(sys.argv[1]):
    try: cf.append(json.loads(l))
    except Exception: pass
rt = [json.loads(l) for l in open(sys.argv[2])]
def find(t, **kw):
    for r in cf:
        if r["t"] == t and all(r.get(k) == v for k, v in kw.items()) and "c" in r: return r
for r in rt:
    if r["t"] == "th1fmorph":
        c = find("hmorph", tag="gauss", p=r["p"])
        a, b = np.array(r["c"]), np.array(c["c"])
        print("th1fmorph p=%-5s max|cf-root|/max=%.2e  root min=%.3g root sum=%.6f cf sum=%.6f" % (r["p"], np.max(np.abs(a-b))/a.max(), a.min(), a.sum(), b.sum()))
    else:
        c = find("mmorph", mode=r["mode"], nt=r["nt"], p=r["p"])
        pr = np.array(r["probs"]); cc = np.array(c["c"]) / np.sum(c["c"])
        e = np.linspace(0, 10, 201); ctr = 0.5*(e[1:]+e[:-1])
        mu = lambda p: (p*ctr).sum()/p.sum()
        print("RooMomentMorph %-10s nt=%d p=%-5s max|cf-root|/max=%.2e  mean root=%.4f cf=%.4f" % (r["mode"], r["nt"], r["p"], np.max(np.abs(pr-cc))/pr.max(), mu(pr), mu(cc)))
