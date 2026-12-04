"""T5 interop: independent reference for the SLv2 (arXiv:1809.05548) coefficients and domain probes.
usage: python ext2_interop_sl_ref.py <interop_sl harness> <workdir>
Reference (derived here, mpmath at 50 digits): per bin m2 = B^2 + 2C^2, m3 = 6 B^2 C + 8 C^3 = 6 m2 C - 4 C^3,
A = m1 - C;  C = -sign(m3) sqrt(2 m2) cos(4pi/3 + atan(sqrt(8 m2^3/m3^2 - 1))/3)   (paper's root, |C| smallest);
off-diagonal: m2_ij = B_i B_j rho + 2 C_i C_j rho^2 -> rho = (sqrt((B_iB_j)^2 + 8 C_iC_j m2_ij) - B_iB_j)/(4 C_iC_j)."""
import json, subprocess, sys, os, random
import mpmath as mp
mp.mp.dps = 50
H, wd = sys.argv[1], sys.argv[2]
os.makedirs(wd, exist_ok=True)


def ref(m1, cov, m3):
    p = len(m1); A, B, C = [], [], []
    for i in range(p):
        m2 = mp.mpf(cov[i][i]); t = mp.mpf(m3[i])
        if t == 0:
            c = mp.mpf(0)
        else:
            c = -mp.sign(t) * mp.sqrt(2 * m2) * mp.cos(4 * mp.pi / 3 + mp.atan(mp.sqrt(8 * m2 ** 3 / t ** 2 - 1)) / 3)
        assert abs(6 * m2 * c - 4 * c ** 3 - t) < mp.mpf(10) ** -30 * max(1, abs(t))
        b = mp.sqrt(m2 - 2 * c * c)
        A.append(mp.mpf(m1[i]) - c); B.append(b); C.append(c)
    rho = [[mp.mpf(1) if i == j else None for j in range(p)] for i in range(p)]
    for i in range(p):
        for j in range(p):
            if i != j:
                bb, cc, m = B[i] * B[j], C[i] * C[j], mp.mpf(cov[i][j])
                rho[i][j] = m / bb if cc == 0 else (mp.sqrt(bb * bb + 8 * cc * m) - bb) / (4 * cc)
    return A, B, C, rho


def run(sl):
    f = os.path.join(wd, "sl_in.json"); json.dump(sl, open(f, "w"))
    r = subprocess.run([H, "json", f, "--limits"], capture_output=True, text=True, timeout=300)
    return json.loads(r.stdout) if r.returncode == 0 else {"crash": r.stderr[-400:]}


def make(p, rng, skew_frac):
    # random PSD covariance with unit-ish scale, m1 ~ 5-50, m3 = skew_frac * max allowed
    L = [[rng.gauss(0, 1) if j <= i else 0.0 for j in range(p)] for i in range(p)]
    cov = [[sum(L[i][k] * L[j][k] for k in range(p)) + (0.5 if i == j else 0) for j in range(p)] for i in range(p)]
    m1 = [rng.uniform(5, 50) for _ in range(p)]
    m3 = [rng.choice([-1, 1]) * skew_frac * rng.uniform(0.05, 1.0) * 2 * 2 ** 0.5 * cov[i][i] ** 1.5 for i in range(p)]
    return m1, cov, m3


rng = random.Random(11)
worst = {"a": 0, "b": 0, "c": 0, "rho": 0}
nok = nerr = 0
for trial in range(40):
    p = rng.choice([1, 2, 3, 5])
    m1, cov, m3 = make(p, rng, rng.choice([0.0, 0.3, 0.9, 0.999]))
    sl = {"observed": [round(x) for x in m1], "background": m1, "covariance": cov, "third_moments": m3,
          "signal_nominal": [1.0] * p, "bin_names": [f"b{i}" for i in range(p)]}
    out = run(sl)
    co = out.get("coeffs", {})
    if "a" not in co:
        nerr += 1
        print(f"trial {trial} p={p}: no coefficients: {str(out)[:300]}")
        continue
    A, B, C, rho = ref(m1, cov, m3)
    for i in range(p):
        for k, (x, y) in {"a": (co["a"][i], A[i]), "b": (co["b"][i], B[i]), "c": (co["c"][i], C[i])}.items():
            worst[k] = max(worst[k], float(abs(mp.mpf(x) - y) / max(1, abs(y))))
        for j in range(p):
            if i != j:
                # a reference |rho| > 1 means the moments are not representable; the code clamps
                y = rho[i][j]
                if isinstance(y, mp.mpc) or abs(y) > 1:
                    continue
                worst["rho"] = max(worst["rho"], float(abs(mp.mpf(co["rho"][i][j]) - y)))
    nok += 1
print(f"coefficient check: {nok} payloads compared, {nerr} without coefficients; worst rel diff {worst}")

# ---- domain probes
def probe(label, m1, cov, m3, obs=None):
    p = len(m1)
    sl = {"observed": obs or [round(x) for x in m1], "background": m1, "covariance": cov, "third_moments": m3,
          "signal_nominal": [1.0] * p, "bin_names": [f"b{i}" for i in range(p)]}
    out = run(sl)
    co = out.get("coeffs", {})
    print(f"--- {label}: in m1={m1} m2diag={[cov[i][i] for i in range(p)]} m3={m3}")
    if "a" in co:
        print(f"    a={co['a']} b={co['b']} c={co['c']} rho={co['rho']}")
        print(f"    reproduced m1={co['rep_m1']} m2={co['rep_m2']} m3={co['rep_m3']}")
    else:
        print(f"    {str(co or out)[:300]}")
    print(f"    limits: {json.dumps(out.get('limits'))[:400]}")

v = 4.0; mx = 2 * 2 ** 0.5 * v ** 1.5  # 22.63
probe("m3 at 0.999 of the bound", [10.0], [[v]], [0.999 * mx])
probe("m3 = 2x the bound (outside domain)", [10.0], [[v]], [2 * mx])
probe("m3 = 100x the bound", [10.0], [[v]], [100 * mx])
probe("m3 = -2x the bound", [10.0], [[v]], [-2 * mx])
probe("m3 tiny (c -> 0), 2 bins correlated", [10.0, 12.0], [[v, 3.0], [3.0, v]], [1e-300, 1e-300])
probe("one bin c=0, other skewed, correlated", [10.0, 12.0], [[v, 3.0], [3.0, v]], [0.0, 0.9 * mx])
probe("negative correlation with opposite skews (disc < 0?)", [10.0, 12.0], [[v, -3.9], [-3.9, v]], [0.95 * mx, 0.95 * mx])
probe("zero-variance bin", [10.0, 12.0], [[0.0, 0.0], [0.0, v]], [0.0, 0.5 * mx])
probe("zero-variance bin with nonzero m3 (inconsistent)", [10.0, 12.0], [[0.0, 0.0], [0.0, v]], [5.0, 0.5 * mx])
probe("non-PSD covariance", [10.0, 12.0], [[v, 6.0], [6.0, v]], [0.0, 0.0])
probe("a + b t + c t^2 < 0 inside range (small m1, large skew)", [1.0], [[v]], [-0.99 * mx], obs=[0])
probe("strong positive skew, low mean (min of quadratic below 0)", [0.5], [[v]], [0.99 * mx], obs=[3])
