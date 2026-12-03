"""mpmath (60 digit) references for ext_b4pdf_main TSV rows. Usage: python ref_main.py main.tsv"""
import sys, math, mpmath as mp
mp.mp.dps = 60
F = lambda s: mp.mpf(s)
worst = {}
def rel(a, b):
    a, b = mp.mpf(a), mp.mpf(b)
    if b == 0: return mp.mpf(0) if a == 0 else mp.inf
    return abs(a - b) / abs(b)
def note(fam, err, desc):
    worst.setdefault(fam, []).append((float(err) if mp.isfinite(err) else float("inf"), desc))
def isnum(s): return not s.startswith("ERR")
def Phi(t): return mp.ncdf(t)
def tgauss(x, mu, s, lo, hi):
    return mp.npdf(x, mu, s) / (Phi((hi - mu) / s) - Phi((lo - mu) / s))
def nexp(x, lam, lo, hi):
    if lam == 0: return 1 / (hi - lo)
    return lam * mp.exp(lam * (x - lo)) / mp.expm1(lam * (hi - lo))

rows = [l.rstrip("\n").split("\t") for l in open(sys.argv[1])]
p = [F(125), F("1.1"), F("-0.12"), F("-0.03"), F("0.7")]
mlo, mhi, slo, shi = F(100), F(150), F("0.5"), F(30)
for r in rows:
    k = r[0]
    if k == "P1":
        name, m, sm = r[1], F(r[2]), F(r[3])
        q = nexp(sm, p[2], slo, shi)
        g = tgauss(m, p[0], p[1] * sm, mlo, mhi)
        if name in ("A_cond_x_q",): ref = g * q
        elif name in ("F_cond_only", "G_bare_leaf"): ref = g
        elif name == "C_addcond_x_q": ref = (p[4] * g + (1 - p[4]) * nexp(m, p[3], mlo, mhi)) * q
        else: ref = None
        if ref is not None and isnum(r[4]):
            note("P1 cond density " + name, rel(r[4], ref), f"m={r[2]} sm={r[3]} got {r[4]} ref {mp.nstr(ref, 17)}")
        if isnum(r[4]):
            note("P1 grad FD " + name, F(r[5]), f"m={r[2]} sm={r[3]} param {r[6]}")
            margin = F(r[8]) if name not in ("F_cond_only", "G_bare_leaf") else 1
            note("P1 int_m p / marginal(sm) - 1 " + name, abs(F(r[7]) / margin - 1), f"sm={r[3]} ratio={mp.nstr(F(r[7]) / margin, 12)}")
    elif k == "P1S":
        m = F(r[1]); mu, s, lam = F(125), F(5), F("-0.05")
        f = lambda x: mp.exp(-((x - mu) / s) ** 2 / 2 + lam * x)
        ref = f(m) / mp.quad(f, [100, 125, 150])
        note("P1S same-obs product density", rel(r[2], ref), f"m={r[1]}")
        note("P1S grad FD", F(r[3]), f"m={r[1]}")
    elif k == "DCB":
        nl, nr, al, ar, lo, hi = map(F, r[1:7]); mu, s = F(125), F("1.5")
        def f(x):
            t = (x - mu) / s
            if t <= -al: return mp.exp(-al * al / 2) * (1 - al / nl * (al + t)) ** (-nl)
            if t >= ar: return mp.exp(-ar * ar / 2) * (1 - ar / nr * (ar - t)) ** (-nr)
            return mp.exp(-t * t / 2)
        pts = sorted({lo, hi} | {v for v in (mu - al * s, mu, mu + ar * s) if lo < v < hi})
        pts = sorted(set(pts) | set(mp.linspace(lo, hi, 40)))
        Iref = mp.quad(f, pts)
        if not isnum(r[7]): note("DCB integral", mp.inf, f"ERR {r[1:7]}"); continue
        note("DCB integral", rel(r[7], Iref), f"nl,nr,al,ar,lo,hi={r[1:7]} got {r[7]} ref {mp.nstr(Iref, 17)}")
        for j in range(5):
            x, v = F(r[8 + 2 * j]), F(r[9 + 2 * j])
            note("DCB density", rel(v / F(r[7]), f(x) / Iref), f"nl,nr,al,ar,lo,hi={r[1:7]} x={r[8+2*j]}")
    elif k == "GEN":
        s, mu, sc = F(r[1]), F(r[2]), F(r[3])
        Iref = sc * s * mp.sqrt(2 * mp.pi) * (Phi((1 - mu) / s) - Phi(-mu / s))
        dref = sc / Iref
        note("Generic narrow-peak integral", rel(r[4], Iref) if isnum(r[4]) else mp.inf, f"sigma={r[1]} mu={r[2]} scale={r[3]} got {r[4]} ref {mp.nstr(Iref, 10)}")
        note("Generic narrow-peak density", rel(r[5], dref) if isnum(r[5]) else mp.inf, f"sigma={r[1]} mu={r[2]} scale={r[3]} got {r[5][:60]} ref {mp.nstr(dref, 10)}")
    elif k in ("PRODGEN", "PRODGAU"):
        s = F(r[1]); mu = F("0.5519462")
        f = lambda x: mp.exp(-((x - mu) / s) ** 2 / 2 - 2 * x)
        ref = f(mu) / mp.quad(f, [0, mu - 10 * s, mu, mu + 10 * s, 1])
        note(k + " density", rel(r[2], ref) if isnum(r[2]) else mp.inf, f"sigma={r[1]} got {r[2][:50]} ref {mp.nstr(ref, 10)}")
    elif k == "GEN2":
        s, mu = F(r[1]), F(r[2])
        Iref = s * mp.sqrt(2 * mp.pi) * (Phi((1 - mu) / s) - Phi(-mu / s)) * F("0.2") * mp.sqrt(2 * mp.pi) * (Phi(F("0.5") / F("0.2")) - Phi(-F("0.5") / F("0.2")))
        note("Generic 2D integral", rel(r[3], Iref), f"sigma={r[1]} mu={r[2]} got {r[3]} ref {mp.nstr(Iref, 10)}")
    elif k == "DIJ":
        lo, hi = F(r[1]), F(r[2]); pv = [F(v) for v in r[3].split(",")]; S = F(13000)
        def f(x):
            u = x / S; lu = mp.log(u)
            e = pv[0] * mp.log(1 - u) + sum(pk * lu ** (j + 1) for j, pk in enumerate(pv[1:]))
            return mp.exp(e)
        g = lambda t: f(mp.exp(t)) * mp.exp(t)
        Iref = mp.quad(g, mp.linspace(mp.log(lo), mp.log(hi), 12) + [mp.log(hi)])
        Iref = mp.quad(g, sorted(set(mp.linspace(mp.log(lo), mp.log(hi), 12)) | {mp.log(hi) - d for d in (F("1e-3"), F("1e-6"), F("1e-9")) if mp.log(hi) - d > mp.log(lo)}))
        if not isnum(r[4]): note("Dijet integral", mp.inf, r[4]); continue
        note("Dijet integral", rel(r[4], Iref), f"[{r[1]},{r[2]}] p={r[3]} got {r[4]} ref {mp.nstr(Iref, 12)}")
        for j in range(3):
            x, v = F(r[5 + 2 * j]), F(r[6 + 2 * j])
            note("Dijet density", rel(v / F(r[4]), f(x) / Iref), f"[{r[1]},{r[2]}] p={r[3]} x={r[5+2*j]}")
    elif k == "ARG":
        c, pp, lo, hi = map(F, r[1:5]); m0 = F("5.29")
        def f(x):
            u = 1 - (x / m0) ** 2
            return x * u ** pp * mp.exp(c * u) if u > 0 else mp.mpf(0)
        b = min(hi, m0)
        Iref = mp.quad(f, mp.linspace(lo, b, 6) + [b - F("1e-6"), b - F("1e-10")] if True else None)
        Iref = mp.quad(f, sorted(set(mp.linspace(lo, b, 6)) | {b - F("1e-4"), b - F("1e-8"), b - F("1e-12")}))
        note("Argus integral", rel(r[5], Iref), f"c={r[1]} p={r[2]} [{r[3]},{r[4]}] got {r[5]} ref {mp.nstr(Iref, 12)}")
        for j in range(2):
            x, v = F(r[6 + 2 * j]), F(r[7 + 2 * j])
            note("Argus density", rel(v / F(r[5]), f(x) / Iref), f"c={r[1]} p={r[2]} [{r[3]},{r[4]}] x={r[6+2*j]}")
    elif k == "HIST":
        edges = [100.0 + 1.6 * kk + 0.3 * math.sin(kk * 0.7) for kk in range(51)]
        conts = [1.0 + math.sin(kk * 1.3) ** 2 * 40.0 for kk in range(50)]
        E = [F(e) for e in edges]; C = [F(c) for c in conts]; lo, hi = F(r[2]), F(r[3])
        dens = [C[i] / (E[i + 1] - E[i]) for i in range(50)]
        if r[1] == "PiecewiseConstant":
            Iref = sum(dens[i] * max(0, min(hi, E[i + 1]) - max(lo, E[i])) for i in range(50))
        else:
            cen = [(E[i] + E[i + 1]) / 2 for i in range(50)]
            segs = [(E[0], cen[0], dens[0], dens[0])] + [(cen[i], cen[i + 1], dens[i], dens[i + 1]) for i in range(49)] + [(cen[49], E[50], dens[49], dens[49])]
            Iref = 0
            for a0, b0, da, db in segs:
                a, b = max(lo, a0), min(hi, b0)
                if b > a:
                    fa = da + (a - a0) / (b0 - a0) * (db - da); fb = da + (b - a0) / (b0 - a0) * (db - da)
                    Iref += (fa + fb) / 2 * (b - a)
        note("Hist integral", rel(r[4], Iref), f"{r[1]} [{r[2]},{r[3]}] got {r[4]} ref {mp.nstr(Iref, 14)}")
    elif k == "ADD":
        name = r[1]; xs = [100, 115, 125, 179]
        g = lambda x: tgauss(x, 125, 2, 100, 180); e = lambda x: nexp(x, F("-0.05"), 100, 180); ch = lambda x: (1 + F("0.3") * ((2 * x - 280) / 80)) / 80
        W = {"nonrec_f0.3": ([F("0.3"), F("0.7")], [g, e]), "nonrec_f1.3": ([F("1.3"), F("-0.3")], [g, e]), "nonrec_f-0.2": ([F("-0.2"), F("1.2")], [g, e]),
             "nonrec3_sum1.4": ([F("0.6"), F("0.8"), F("-0.4")], [g, e, ch]),
             "rec3_0.5_0.4": ([F("0.5"), F("0.5") * F("0.4"), F("0.5") * F("0.6")], [g, e, ch]),
             "rec3_1.5_0.4": ([F("1.5"), F("-0.5") * F("0.4"), F("-0.5") * F("0.6")], [g, e, ch]),
             "rec3_-0.5_0.4": ([F("-0.5"), F("1.5") * F("0.4"), F("1.5") * F("0.6")], [g, e, ch]),
             "ext_10_30": ([F(10) / 40, F(30) / 40], [g, e]), "ext_10_-3": ([F(10) / 7, F(-3) / 7], [g, e]), "ext_-10_30": ([F(-10) / 20, F(30) / 20], [g, e])}
        if name in W:
            w, comps = W[name]
            for j, x in enumerate(xs):
                ref = sum(wi * c(F(x)) for wi, c in zip(w, comps))
                note("AddPdf density", rel(r[2 + j], ref) if isnum(r[2 + j]) else mp.inf, f"{name} x={x} got {r[2+j]} ref {mp.nstr(ref, 12)}")
    elif k == "TG" or k == "TCB":
        if k == "TG": lo, hi = F(r[1]), F(r[2]); off = 3; a = None
        else: a, n, lo, hi = F(r[1]), F(r[2]), F(r[3]), F(r[4]); off = 5
        def f(x):
            if a is None: return mp.exp(-x * x / 2)
            t = x if a > 0 else -x; aa = abs(a)
            if t >= -aa: return mp.exp(-t * t / 2)
            return (n / aa) ** n * mp.exp(-aa * aa / 2) / (n / aa - aa - t) ** n
        pts = sorted({lo, hi} | ({-a} if a is not None and lo < -a < hi else set()) | ({a} if a is not None and lo < a < hi else set()))
        pts = sorted(set(pts) | set(mp.linspace(lo, hi, 60)))
        Iref = mp.quad(f, pts)
        if a is None: Iref = mp.sqrt(mp.pi / 2) * ((mp.erfc(lo / mp.sqrt(2)) - mp.erfc(hi / mp.sqrt(2))) if lo >= 0 else (mp.erfc(-hi / mp.sqrt(2)) - mp.erfc(-lo / mp.sqrt(2))))
        for j in range(3):
            x, v = F(r[off + 2 * j]), r[off + 1 + 2 * j]
            ref = f(x) / Iref
            if not isnum(v): note(k + " far-window density", mp.inf, f"{r[1:off]} x={r[off+2*j]} {v[:40]} ref {mp.nstr(ref, 8)}"); continue
            if ref < mp.mpf("1e-300"): note(k + " far-window density (ref underflows double)", 0 if F(v) == 0 else mp.inf, f"{r[1:off]} x={r[off+2*j]}"); continue
            note(k + " far-window density", rel(v, ref), f"{r[1:off]} x={r[off+2*j]} got {v} ref {mp.nstr(ref, 17)}")
    elif k == "TEXP":
        lam, lo, hi = F(r[1]), F(r[2]), F(r[3])
        Iref = (hi - lo) if lam == 0 else mp.exp(lam * lo) * mp.expm1(lam * (hi - lo)) / lam
        dref = (hi**2 - lo**2) / 2 * (1 + lam * (hi**3 - lo**3) / (hi**2 - lo**2) * 2 / 3) if abs(lam) < mp.mpf("1e-25") else (mp.exp(lam * hi) * (hi / lam - 1 / lam**2) - mp.exp(lam * lo) * (lo / lam - 1 / lam**2))
        if isnum(r[4]):
            if Iref > mp.mpf("1e-300") and Iref < mp.mpf("1e300"):
                note("Exponential integral", rel(r[4], Iref), f"lam={r[1]} [{r[2]},{r[3]}] got {r[4]} ref {mp.nstr(Iref, 17)}")
                note("Exponential dI/dlam", rel(r[5], dref), f"lam={r[1]} [{r[2]},{r[3]}] got {r[5]} ref {mp.nstr(dref, 17)}")
        for j in range(3):
            x, v = F(r[6 + 2 * j]), r[7 + 2 * j]
            ref = nexp(x, lam, lo, hi)
            if not isnum(v): note("Exponential density", mp.inf if ref > mp.mpf("1e-300") else 0, f"lam={r[1]} [{r[2]},{r[3]}] x={r[6+2*j]} {v[:50]} ref {mp.nstr(ref, 8)}"); continue
            if ref < mp.mpf("1e-300"): continue
            note("Exponential density", rel(v, ref), f"lam={r[1]} [{r[2]},{r[3]}] x={r[6+2*j]} got {v} ref {mp.nstr(ref, 17)}")
    elif k == "TPOW":
        a, lo, hi = F(r[1]), F(r[2]), F(r[3])
        Iref = mp.quad(lambda x: x ** a, [lo, hi]); dref = mp.quad(lambda x: x ** a * mp.log(x), [lo, hi])
        note("PowerLaw integral", rel(r[4], Iref), f"alpha={r[1]} [{r[2]},{r[3]}] got {r[4]} ref {mp.nstr(Iref, 17)}")
        note("PowerLaw dI/dalpha", rel(r[5], dref), f"alpha={r[1]} [{r[2]},{r[3]}]")
        for j in range(3):
            x, v = F(r[6 + 2 * j]), F(r[7 + 2 * j])
            note("PowerLaw density", rel(v, x ** a / Iref), f"alpha={r[1]} [{r[2]},{r[3]}] x={r[6+2*j]}")
    elif k == "TCHEB":
        lo, hi = F(r[2]), F(r[3]); cs = [F(c) for c in r[4].split(",")]
        f = lambda x: 1 + sum(c * mp.chebyt(j + 1, (2 * x - 280) / 80) for j, c in enumerate(cs))
        Iref = mp.quad(f, [lo, (lo + hi) / 2, hi])
        note("Chebychev integral", rel(r[5], Iref), f"order={r[1]} [{r[2]},{r[3]}] got {r[5]} ref {mp.nstr(Iref, 17)}")
        for j in range(3):
            x, v = F(r[6 + 2 * j]), F(r[7 + 2 * j])
            note("Chebychev density", rel(v / F(r[5]), f(x) / Iref), f"order={r[1]} [{r[2]},{r[3]}] x={r[6+2*j]}")
    elif k == "TLAN":
        lo, hi = F(r[1]), F(r[2])
        def phi(l):
            g = lambda t: mp.exp(-t * mp.log(t) - l * t) * mp.sin(mp.pi * t) if t > 0 else mp.mpf(0)
            T = 80 if l < 0 else max(10, int(60 / max(l, 1)) + 2)
            return mp.quad(g, list(range(0, T + 1)) if l < 5 else [0, F(1) / l, F(10) / l, F(60) / l]) / mp.pi
        def cdfdiff(a, b):
            g = lambda t: mp.exp(-t * mp.log(t)) * mp.sin(mp.pi * t) * (mp.exp(-a * t) - mp.exp(-b * t)) / t if t > 0 else (b - a)
            if a >= 5: pts = [0, F(1) / b, F(1) / a, F(10) / a, F(60) / a]
            else: pts = list(range(0, 81))
            return mp.quad(g, pts) / mp.pi
        Iref = cdfdiff(lo, hi)
        note("Landau integral", rel(r[3], Iref), f"[{r[1]},{r[2]}] got {r[3]} ref {mp.nstr(Iref, 14)}")
        for j in range(2):
            x, v = F(r[4 + 2 * j]), F(r[5 + 2 * j])
            pr = phi(x)
            note("Landau density (unnorm)", rel(v, pr), f"x={r[4+2*j]} got {r[5+2*j]} ref {mp.nstr(pr, 14)}")
    elif k == "TBSQ":
        lo, hi = F(r[1]), F(r[2]); cs = [F(c) ** 2 for c in ("0.8", "-0.5", "1.3", "-0.01", "0.9", "1.1")]
        f = lambda x: sum(c * mp.binomial(5, j) * ((x - 100) / 80) ** j * (1 - (x - 100) / 80) ** (5 - j) for j, c in enumerate(cs))
        Iref = mp.quad(f, [lo, hi])
        note("Bernstein squared integral", rel(r[3], Iref), f"[{r[1]},{r[2]}] got {r[3]} ref {mp.nstr(Iref, 17)}")
        for j in range(3):
            x, v = F(r[4 + 2 * j]), F(r[5 + 2 * j])
            note("Bernstein squared density", rel(v / F(r[3]), f(x) / Iref), f"[{r[1]},{r[2]}] x={r[4+2*j]}")
for fam, lst in worst.items():
    lst.sort(key=lambda t: -t[0]); nb = sum(1 for e, _ in lst if e > 1e-9)
    print(f"{fam:52s} cases={len(lst):3d} max rel err={lst[0][0]:.2e} cases>1e-9: {nb}")
    for e, d in lst[:6]:
        if e > 1e-11: print(f"      {e:.2e}  {d}")
