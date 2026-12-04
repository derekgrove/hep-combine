"""Compare native `combine-fit bayesian` results (jsonl) with exact references (ref.log lines)."""
import json, sys, statistics as st
from collections import defaultdict

ref = {}
for line in open(sys.argv[2]):
    key, js = line.split(" ", 1)
    ref[key] = json.loads(js)
runs = defaultdict(list)
fails = []
for line in open(sys.argv[1]):
    r = json.loads(line)
    k = (r["card"], r["prior"], r["rmin"], r["rmax"], r["interval"], r["method"])
    if r["rc"] != 0:
        fails.append((k, r.get("stderr", "")[-160:].replace("\n", " ")))
        continue
    runs[k].append(r)

print("card | prior | range | interval | method | exact | mean over seeds (n) | sd over seeds | mean reported err | dev/(sd/sqrt n) | worst rhat | min ess | acc")
for k, rs in runs.items():
    card, prior, rmin, rmax, interval, method = k
    rk = f"{card}|{prior}|{rmin}|{rmax}"
    if rk not in ref:
        continue
    ex = ref[rk]
    if interval == "upper":
        exv = ex["upper"]; vals = [r["upper"] for r in rs]
    elif interval == "central":
        exv = tuple(ex["central"]); vals = [(r["lower"], r["upper"]) for r in rs]
    else:
        exv = tuple(ex["hpd"]); vals = [(r["lower"], r["upper"]) for r in rs]
    def fmt1(ev, vs):
        m = st.mean(vs); sd = st.stdev(vs) if len(vs) > 1 else 0.0
        z = (m - ev) / (sd / len(vs) ** 0.5) if sd > 0 else (float("inf") if abs(m - ev) > 1e-6 * max(1, abs(ev)) else 0.0)
        return m, sd, z
    errs = [r.get("limit_err") for r in rs if r.get("limit_err") is not None]
    me = st.mean(errs) if errs else None
    rh = max([r.get("split_rhat", 0) or 0 for r in rs]); ess = min([r.get("ess", 1e9) or 1e9 for r in rs]); acc = st.mean([r.get("acceptance_rate", 0) or 0 for r in rs])
    if interval == "upper":
        m, sd, z = fmt1(exv, vals)
        print(f"{card} | {prior} | [{rmin},{rmax}] | upper | {method} | {exv:.4f} | {m:.4f} ({len(vals)}) | {sd:.4f} | {me if me is None else round(me,5)} | {z:+.1f} | {rh:.4f} | {ess:.0f} | {acc:.3f}")
    else:
        m0, sd0, z0 = fmt1(exv[0], [v[0] for v in vals]); m1, sd1, z1 = fmt1(exv[1], [v[1] for v in vals])
        print(f"{card} | {prior} | [{rmin},{rmax}] | {interval} | {method} | [{exv[0]:.4f},{exv[1]:.4f}] | [{m0:.4f},{m1:.4f}] ({len(vals)}) | [{sd0:.4f},{sd1:.4f}] | - | [{z0:+.1f},{z1:+.1f}] | {rh:.4f} | {ess:.0f} | {acc:.3f}")
print("\nFAILURES:")
for k, e in fails[:40]:
    print(k, e)
