# T1/eng: counting cards for the EXT-16 / REV-NUM-03 stress, plus their exact covariance.
# usage: python ext2_eng_mk_cov_cards.py <outdir>      (writes <name>.txt and prints the exact reference)
# Every yield is linear in each rateParam / r, so the Poisson Hessian is exactly
#   H_kl = sum_b n_b / mu_b^2 * dmu_b/dth_k * dmu_b/dth_l         (no second-derivative term),
# evaluated at the MLE found here with scipy (L-BFGS-B, tight tolerances, then KKT check).
import os, sys, numpy as np
from scipy.optimize import minimize

out = sys.argv[1]
os.makedirs(out, exist_ok=True)

# card spec: bins {name: obs}, cells [(bin, proc, rate, [params multiplying it])], params {name: (init, lo, hi)}
CARDS = {
  # B1: rateParam R held at 0 (empty bin b) but with positive curvature from bin a, correlated with r
  "B1_boundcorr": dict(bins={"a": 100, "b": 0, "d": 50},
      cells=[("a", "sig", 20, ["r"]), ("a", "bkgA", 30, ["R"]), ("b", "bkgB", 50, ["R"]),
             ("d", "sig", 10, ["r"]), ("d", "bkgD", 5, [])],
      params={"R": (1, 0, 5)}),
  # B2: r itself on its lower bound 0 (data below background)
  "B2_r_on_bound": dict(bins={"a": 80}, cells=[("a", "sig", 20, ["r"]), ("a", "bkg", 100, [])], params={}),
  # B3: several bound parameters, zero (R0,R1) and positive (R) curvature, plus a free nuisance-like R3
  "B3_multi": dict(bins={"a": 100, "b": 0, "d": 50, "z0": 0, "z1": 0, "c": 400},
      cells=[("a", "sig", 20, ["r"]), ("a", "bkgA", 30, ["R"]), ("b", "bkgB", 50, ["R"]),
             ("d", "sig", 10, ["r"]), ("d", "bkgD", 5, ["R3"]), ("z0", "p0", 1, ["R0"]), ("z1", "p1", 1, ["R1"]),
             ("c", "bkgC", 400, ["R3"])],
      params={"R": (1, 0, 5), "R0": (1e-3, 0, 10), "R1": (0.5, 0, 10), "R3": (1, 0, 5)}),
  # B4: exactly flat free direction: R1 and R2 multiply the same single process
  "B4_flat": dict(bins={"a": 100, "d": 40}, cells=[("a", "sig", 20, ["r"]), ("a", "bkg", 50, ["R1", "R2"]), ("d", "sig", 10, ["r"])],
      params={"R1": (1, 0, 5), "R2": (1, 0, 5)}),
  # N1: scales 1e-9 and 1e12 in the same fit
  "N1_twoscales": dict(bins={"a": 10, "s": 1000000, "l": 1000000000000},
      cells=[("a", "sig", 10, ["r"]), ("s", "ps", 1e15, ["Rs"]), ("l", "pl", 1, ["Rl"])],
      params={"Rs": (0.9e-9, 0, 1), "Rl": (9e11, 0, 1e14)}),
  # N2: allowed range [0, 1e-6], interior MLE 5e-7
  "N2_tinyrange": dict(bins={"a": 10, "b": 1000000}, cells=[("a", "sig", 10, ["r"]), ("b", "p", 2e12, ["Rt"])],
      params={"Rt": (0.9e-6, 0, 1e-6)}),
  # N3: strongly anti-correlated pair of scales 1e-6 and 1e6 sharing one bin
  "N3_corrscales": dict(bins={"a": 10, "x": 2000, "y": 10, "z": 10},
      cells=[("a", "sig", 10, ["r"]), ("x", "pA", 1e9, ["Rs"]), ("x", "pB", 1e-3, ["Rb"]),
             ("y", "pA", 1e7, ["Rs"]), ("z", "pB", 1e-5, ["Rb"])],
      params={"Rs": (0.9e-6, 0, 1), "Rb": (0.9e6, 0, 1e9)}),
  # N4: as N3 with the small one at 1e-9 / big one at 1e9 and an even tighter coupling
  "N4_corrscales2": dict(bins={"a": 10, "x": 20000, "y": 4, "z": 4},
      cells=[("a", "sig", 10, ["r"]), ("x", "pA", 1e13, ["Rs"]), ("x", "pB", 1e-5, ["Rb"]),
             ("y", "pA", 4e9, ["Rs"]), ("z", "pB", 4e-9, ["Rb"])],
      params={"Rs": (0.9e-9, 0, 1), "Rb": (0.9e9, 0, 1e12)}),
}

def write(name, c):
    bins = list(c["bins"])
    procs = []
    for (b, p, _, _) in c["cells"]:
        if p not in procs:
            procs.append(p)
    sig = [p for p in procs if p == "sig"]
    order = sig + [p for p in procs if p != "sig"]
    pid = {p: (0 if p == "sig" else i + 1) for i, p in enumerate([q for q in order if q != "sig"])}
    pid["sig"] = 0
    L = [f"imax {len(bins)}", f"jmax {len(procs)-1}", "kmax 0", "bin " + " ".join(bins),
         "observation " + " ".join(f"{c['bins'][b]:.17g}" for b in bins),
         "bin " + " ".join(b for (b, _, _, _) in c["cells"]),
         "process " + " ".join(p for (_, p, _, _) in c["cells"]),
         "process " + " ".join(str(pid[p]) for (_, p, _, _) in c["cells"]),
         "rate " + " ".join(f"{r:.17g}" for (_, _, r, _) in c["cells"])]
    for pn, (init, lo, hi) in c["params"].items():
        for (b, p, _, ps) in c["cells"]:
            if pn in ps:
                L.append(f"{pn} rateParam {b} {p} {init:.17g} [{lo:.17g},{hi:.17g}]")
    open(os.path.join(out, name + ".txt"), "w").write("\n".join(L) + "\n")

def exact(name, c):
    names = ["r"] + list(c["params"])
    lo = [0.0] + [c["params"][p][1] for p in c["params"]]
    hi = [20.0] + [c["params"][p][2] for p in c["params"]]
    x0 = [1.0] + [c["params"][p][0] for p in c["params"]]
    scale = np.array([max(abs(v), 1e-300) for v in x0])
    bins = list(c["bins"])
    def mu(x):
        m = {b: 0.0 for b in bins}
        for (b, p, r, ps) in c["cells"]:
            v = r
            for q in ps:
                v *= x[names.index(q)]
            m[b] += v
        return m
    def nll(u):
        x = u * scale
        m = mu(x)
        s = 0.0
        for b in bins:
            n = c["bins"][b]
            if n > 0:
                if m[b] <= 0:
                    return 1e300
                s += m[b] - n * np.log(m[b])
            else:
                s += m[b]
        return s
    best = None
    for start in [np.array(x0) / scale, np.clip(np.array(x0) / scale * 1.3, 0, None)]:
        r = minimize(nll, start, method="L-BFGS-B", bounds=list(zip(np.array(lo) / scale, np.array(hi) / scale)),
                     options=dict(ftol=1e-15, gtol=1e-12, maxiter=20000, maxfun=200000))
        if best is None or r.fun < best.fun:
            best = r
    x = best.x * scale
    # exact gradient and Hessian (linear yields)
    m = mu(x)
    k = len(names)
    J = {b: np.zeros(k) for b in bins}
    for (b, p, r, ps) in c["cells"]:
        for i, q in enumerate(names):
            if q in ps:
                v = r
                for qq in ps:
                    if qq != q:
                        v *= x[names.index(qq)]
                J[b][i] += v
    g = np.zeros(k); H = np.zeros((k, k))
    for b in bins:
        n = c["bins"][b]
        g += (1 - (n / m[b] if n > 0 else 0)) * J[b]
        if n > 0:
            H += n / m[b] ** 2 * np.outer(J[b], J[b])
    # second-derivative term for products of two parameters on one cell (B4)
    for (b, p, r, ps) in c["cells"]:
        if len(ps) == 2:
            i, j = names.index(ps[0]), names.index(ps[1])
            n = c["bins"][b]
            w = (1 - n / m[b]) * r
            H[i, j] += w; H[j, i] += w
    held = [(x[i] <= lo[i] + 1e-12 * max(abs(lo[i]), 1e-300) and g[i] > 0) or (x[i] >= hi[i] * (1 - 1e-12) and g[i] < 0) for i in range(k)]
    free = [i for i in range(k) if not held[i]]
    print(f"## {name}: exact MLE (scipy) " + ", ".join(f"{names[i]}={x[i]:.10e}" for i in range(k)))
    print("   gradient " + ", ".join(f"{names[i]}={g[i]:+.4e}" for i in range(k)) + f" | held at bound: {[names[i] for i in range(k) if held[i]]}")
    ev = np.linalg.eigvalsh(H)
    print(f"   exact Hessian eigenvalues {ev}")
    try:
        Ci = np.linalg.inv(H[np.ix_(free, free)])
        print("   sigma (inverse of FREE block, held removed): " + ", ".join(f"{names[i]}={np.sqrt(Ci[a, a]):.6e}" for a, i in enumerate(free)))
        if len(free) >= 2:
            a, b2 = 0, 1
    except np.linalg.LinAlgError:
        print("   free block singular")
    try:
        C = np.linalg.inv(H)
        print("   sigma (inverse of FULL Hessian): " + ", ".join(f"{names[i]}={np.sqrt(C[i, i]) if C[i,i] > 0 else float('nan'):.6e}" for i in range(k)))
        if k >= 3:
            print("   correlations (full): " + ", ".join(f"{names[i]}/{names[j]}={C[i,j]/np.sqrt(abs(C[i,i]*C[j,j])):+.6f}" for i in range(k) for j in range(i+1, k)))
    except np.linalg.LinAlgError:
        print("   full Hessian singular")

for name, c in CARDS.items():
    write(name, c)
    exact(name, c)
