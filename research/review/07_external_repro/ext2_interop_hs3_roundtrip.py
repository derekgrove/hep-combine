"""T5 interop: HS3 v0.2 export -> import identity on the NLL.
usage: python ext2_interop_hs3_roundtrip.py <combine-fit binary> <interop_nll harness> <input card or json> <workdir> [npts]
Exports <input> with `combine-fit hs3 <input> --to-hs3`, re-imports it with import_model_from_hs3_json (via the
harness), and compares Model::nll at random points (all parameters perturbed) and the global fit."""
import json, subprocess, sys, os, random

cfb, harness, inp, wd = sys.argv[1:5]
npts = int(sys.argv[5]) if len(sys.argv) > 5 else 20
base = os.path.splitext(os.path.basename(inp))[0]
hs3 = os.path.join(wd, base + ".rt.hs3.json")
r = subprocess.run([cfb, "hs3", inp, "--to-hs3", hs3], capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(inp)))
if r.returncode:
    print(f"{base}: export failed: {r.stderr.strip()[-300:]}"); sys.exit(0)


def q(path, lines):
    p = subprocess.run([harness, path], input="\n".join(lines) + "\n", capture_output=True, text=True,
                       cwd=os.path.dirname(os.path.abspath(inp)), timeout=600)
    if p.returncode:
        return None, p.stderr.strip()[-300:]
    return [json.loads(l) for l in p.stdout.splitlines()], None


a, err = q(inp, ["names"])
if a is None:
    print(f"{base}: harness failed on input: {err}"); sys.exit(0)
b, err = q(hs3, ["names"])
if b is None:
    print(f"{base}: HS3 re-import FAILED: {err}"); sys.exit(0)
na, nb = a[0], b[0]
same_names = na["names"] == nb["names"]
diffs = {k: (na[k], nb[k]) for k in ("bounds", "initial", "constant", "constraints", "poisson", "poi", "n_bins", "bb") if na[k] != nb[k]}
rng = random.Random(7)
pts = []
for _ in range(npts):
    kv = []
    for n, x0, (lo, hi) in zip(na["names"], na["initial"], na["bounds"]):
        lo = -1e300 if lo is None else lo
        hi = 1e300 if hi is None else hi
        lo2 = max(lo, x0 - 1.5) if lo == lo else x0 - 1.5
        hi2 = min(hi, x0 + 1.5) if hi == hi else x0 + 1.5
        v = rng.uniform(lo2, hi2) if hi2 > lo2 else x0
        kv.append(f"{n}={v!r}")
    pts.append("nll " + " ".join(kv))
ra, _ = q(inp, pts + ["fit"])
rb, err = q(hs3, pts + ["fit"])
if rb is None:
    print(f"{base}: HS3 eval failed: {err}"); sys.exit(0)
md = 0.0
for x, y in zip(ra[:-1], rb[:-1]):
    if x["nll"] is None or y["nll"] is None:
        if (x["nll"] is None) != (y["nll"] is None): md = float("inf")
        continue
    d = abs(x["nll"] - y["nll"])
    md = max(md, d / max(1.0, abs(x["nll"])))
fa, fb = ra[-1], rb[-1]
fd = abs(fa.get("nll", 0) - fb.get("nll", 0))
print(f"{base}: names_equal={same_names} metadata_diffs={list(diffs)} max_rel_dNLL({npts} random pts)={md:.3e} "
      f"fit_dNLL={fd:.3e} fit_r: {fa.get('point', [None])[-1]} vs {fb.get('point', [None])[-1]}")
for k, v in diffs.items():
    print(f"    {k}: input={str(v[0])[:160]}  hs3={str(v[1])[:160]}")
