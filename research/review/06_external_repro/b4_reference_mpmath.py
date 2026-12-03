import sys, mpmath as mp
mp.mp.dps = 60
F = lambda s: mp.mpf(s)
def rel(a, b):
    a, b = mp.mpf(a), mp.mpf(b)
    if b == 0: return mp.mpf(0) if a == 0 else mp.inf
    return abs(a - b) / abs(b)
worst = {}
def note(fam, err, desc):
    w = worst.setdefault(fam, [])
    w.append((float(err) if mp.isfinite(err) else float("inf"), desc))
rows = [l.rstrip("\n").split("\t") for l in open(sys.argv[1])]
for r in rows:
    k = r[0]
    if k == "W":
        x, y, re, im = map(F, r[1:5]); z = mp.mpc(x, y)
        w = mp.exp(-z * z) * mp.erfc(-1j * z)
        if abs(w.real) > mp.mpf("1e-290"): note("faddeeva Re w", rel(re, w.real), f"x={r[1]} y={r[2]} got {r[3]} ref {mp.nstr(w.real, 17)}")
        elif abs(re) > mp.mpf("1e-290"): note("faddeeva Re w", mp.inf, f"x={r[1]} y={r[2]} got {r[3]} ref {mp.nstr(w.real, 5)}")
        if w.imag != 0: note("faddeeva Im w", rel(im, w.imag), f"x={r[1]} y={r[2]} got {r[4]} ref {mp.nstr(w.imag, 17)}")
    elif k == "CB":
        n, a, I = F(r[1]), F(r[2]), F(r[3]); vals = [F(v) for v in r[4:7]]; m, s = mp.mpf(125), mp.mpf("1.5")
        aa = abs(a)
        def f(x):
            t = (x - m) / s
            if a < 0: t = -t
            if t >= -aa: return mp.exp(-t * t / 2)
            return (n / aa) ** n * mp.exp(-aa * aa / 2) / (n / aa - aa - t) ** n
        junction = m - a * s
        pts = sorted({mp.mpf(100), mp.mpf(180), m} | ({junction} if 100 < junction < 180 else set()))
        Iref = mp.quad(f, pts)
        note("CrystalBall integral", rel(I, Iref), f"n={r[1]} alpha={r[2]} got {r[3]} ref {mp.nstr(Iref, 17)}")
        for x, v in zip((110, 124, 140), vals):
            note("CrystalBall density", rel(v / I, f(mp.mpf(x)) / Iref), f"n={r[1]} alpha={r[2]} x={x}")
    elif k == "VO":
        g, s, I = F(r[1]), F(r[2]), F(r[3]); vals = [F(v) for v in r[4:7]]; m = mp.mpf(125)
        def f(x):
            if s == 0: return (g / 2) / mp.pi / ((x - m) ** 2 + (g / 2) ** 2)
            if g == 0: return mp.exp(-((x - m) / s) ** 2 / 2) / (s * mp.sqrt(2 * mp.pi))
            z = mp.mpc(x - m, g / 2) / (s * mp.sqrt(2)); return (mp.exp(-z * z) * mp.erfc(-1j * z)).real / (s * mp.sqrt(2 * mp.pi))
        sc = max(s, g / 2)
        pts = sorted({mp.mpf(100), mp.mpf(180), m} | {m + d * sc for d in (-30, -8, -3, 3, 8, 30) if 100 < m + d * sc < 180})
        Iref = mp.quad(f, pts)
        note("Voigtian integral", rel(I / vals[1], Iref / f(m)), f"width={r[1]} sigma={r[2]}")
        for x, v in zip((105, 131), (vals[0], vals[2])):
            note("Voigtian density", rel(v / I, f(mp.mpf(x)) / Iref), f"width={r[1]} sigma={r[2]} x={x} got {mp.nstr(v / I, 8)} ref {mp.nstr(f(mp.mpf(x)) / Iref, 8)}")
    elif k == "BE":
        deg, var, I = int(r[1]), int(r[2]), F(r[3]); vals = [F(v) for v in r[4:10]]
        cs = [(1 + mp.mpf("0.9") * mp.sin(mp.mpf(kk) * mp.mpf("1.7"))) if var == 0 else (mp.mpf(1) if kk % 2 == 0 else mp.mpf("1e-9")) for kk in range(deg + 1)]
        # coefficients as the f64 values the Rust side used
        cs = [mp.mpf(float(c)) for c in cs]
        Iref = mp.mpf(80) / (deg + 1) * sum(cs)
        def f(x):
            t = (x - 100) / mp.mpf(80); return sum(c * mp.binomial(deg, kk) * t ** kk * (1 - t) ** (deg - kk) for kk, c in enumerate(cs))
        for x, v in zip(("100", "100.0001", "113.7", "140", "179.9999", "180"), vals):
            note("Bernstein density", rel(v / I, f(mp.mpf(float(x))) / Iref), f"deg={deg} variant={var} x={x}")
    elif k == "AR":
        c, p, I1, I2 = F(r[1]), F(r[2]), F(r[3]), F(r[4]); vals = [F(v) for v in r[5:12]]; m0 = mp.mpf(5.29)
        def f(x):
            u = 1 - (x / m0) ** 2
            return x * u ** p * mp.exp(c * u) if u > 0 else mp.mpf(0)
        Iref = mp.quad(f, mp.linspace(5.0, m0, 9))
        note("Argus integral [5,m0] vs [5,5.3]", rel(I2, I1), f"c={r[1]} p={r[2]} I1={r[3]} I2={r[4]}")
        ms = [5.0, 5.28, 5.29 * (1.0 - 1e-9), 5.29 * (1.0 - 1e-15), 5.29, 5.2900001, 5.3]
        for x, v in zip(ms, vals):
            ref = f(mp.mpf(x)) / Iref
            if ref == 0: note("Argus density", mp.mpf(0) if v == 0 else mp.inf, f"c={r[1]} p={r[2]} m={x!r} got {mp.nstr(v, 5)} ref 0")
            else: note("Argus density", rel(v / I1, ref), f"c={r[1]} p={r[2]} m={x!r} got {mp.nstr(v / I1, 8)} ref {mp.nstr(ref, 8)}")
for fam, lst in worst.items():
    lst.sort(key=lambda t: -t[0]); n_bad = sum(1 for e, _ in lst if e > 1e-9)
    print(f"{fam:34s} cases={len(lst):3d}  max rel err={lst[0][0]:.2e}  cases>1e-9: {n_bad}")
    for e, d in (lst[:14] if fam in ("faddeeva Re w", "Argus density") else lst[:4]):
        if e > 1e-12: print(f"      {e:.2e}  {d}")
