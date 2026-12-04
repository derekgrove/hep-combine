# Independent numpy/scipy reference for src/morph.rs dumps (examples/pdf_morph.rs -> morph.jsonl).
import sys, json, numpy as np, warnings
from scipy.interpolate import CubicSpline, Akima1DInterpolator, PchipInterpolator, RBFInterpolator
from scipy.stats import norm
rows = []
for l in open(sys.argv[1]):
    try: rows.append(json.loads(l))
    except Exception: print("RAW", l.strip()[:300])
A = lambda v: np.array([np.nan if x is None else x for x in v], float)
out = []
def P(*a): out.append(" ".join(str(x) for x in a)); print(*a)

# ---------------- horizontal morph: exact quantile-interpolation reference ----------------
def segs(edges, h):
    I = h.sum(); s = []; y = 0.0
    for k, v in enumerate(h):
        if v > 0: s.append((y, y + v / I, edges[k], edges[k+1])); y += v / I
    s[-1] = (s[-1][0], 1.0, s[-1][2], s[-1][3]); return s
def qf(s, y):  # quantile on the segment that contains y (open interval)
    for (y0, y1, x0, x1) in s:
        if y0 <= y <= y1: return x0 + (y - y0) / (y1 - y0) * (x1 - x0)
    raise ValueError
def ref_hmorph(edges, a, b, plo, phi, p):
    if plo > phi: a, b, plo, phi = b, a, phi, plo
    w = min(max((p - plo) / (phi - plo), 0), 1)
    I1, I2 = a.sum(), b.sum()
    if I1 == 0 and I2 == 0: return np.zeros(len(a))
    if I1 == 0: return w * b
    if I2 == 0: return (1 - w) * a
    s1, s2 = segs(edges, a), segs(edges, b)
    Y = sorted(set([0.0, 1.0] + [t[1] for t in s1] + [t[1] for t in s2]))
    pieces = []  # (Ya, Yb, Qa, Qb) of morphed quantile on each y interval
    for Ya, Yb in zip(Y[:-1], Y[1:]):
        if Yb <= Ya: continue
        ym = 0.5 * (Ya + Yb)
        def seg_of(s):
            for t in s:
                if t[0] <= ym <= t[1]: return t
            return max((t for t in s if t[0] <= ym), key=lambda t: t[0])
        t1, t2 = seg_of(s1), seg_of(s2)
        q = lambda t, y: t[2] + (y - t[0]) / (t[1] - t[0]) * (t[3] - t[2])
        Qa = (1 - w) * q(t1, Ya) + w * q(t2, Ya); Qb = (1 - w) * q(t1, Yb) + w * q(t2, Yb)
        pieces.append((Ya, Yb, Qa, Qb))
    def F(x):
        if x <= pieces[0][2]: return 0.0
        for (Ya, Yb, Qa, Qb) in pieces:
            if x <= Qb:
                if x < Qa: return Ya  # in a jump gap
                return Ya + (x - Qa) / (Qb - Qa) * (Yb - Ya) if Qb > Qa else Yb
        return 1.0
    Fe = np.array([F(x) for x in edges]); Fe[0] = 0; Fe[-1] = 1
    return ((1 - w) * I1 + w * I2) * np.diff(Fe)
tpl = [r for r in rows if r["t"] == "tpl"][0]
for r in rows:
    if r["t"] != "hmorph": continue
    if "err" in r: P("HMORPH", r["tag"], "p=", r["p"], "ERR", r["err"]); continue
    e, a, b, c, d, fd = (A(r[k]) for k in ("edges", "a", "b", "c", "d", "fd"))
    ref = ref_hmorph(e, a, b, r["plo"], r["phi"], r["p"])
    I = c.sum(); w = min(max((r["p"]-min(r["plo"],r["phi"]))/abs(r["phi"]-r["plo"]),0),1)
    Iexp = (1-w)*(a.sum() if r["plo"]<r["phi"] else b.sum()) + w*(b.sum() if r["plo"]<r["phi"] else a.sum())
    dmax = np.max(np.abs(d - fd)) / max(np.max(np.abs(d)), 1e-300)
    extra = ""
    if r["tag"] == "gauss":  # continuum: Gaussian with interpolated mean/width
        mu, sg, nn = 3 + 3*w, 0.5 + 0.5*w, 100*(1-w) + 300*w
        g = nn * np.diff(norm.cdf(e, mu, sg)); extra = " max|c-gauss(mu,sig interp)|/max=%.2e" % (np.max(np.abs(c - g)) / g.max())
    P("HMORPH %-10s p=%-5s max|c-ref|/max(c)=%.2e  integral rel=%.1e  min(c)=%.2e  deriv vs FD (rel to max|d|)=%.1e%s" % (
        r["tag"], r["p"], np.max(np.abs(c - ref)) / max(c.max(), 1e-300), abs(I - Iexp) / max(Iexp, 1e-300), c.min(), dmax, extra))
for r in rows:
    if r["t"] == "hgrid":
        if "err" in r: P("HGRID p=", r["p"], "ERR", r["err"]); continue
        e = A(tpl["edges"]); g = [A(tpl[k]) for k in ("g1", "g2", "g3")]; p = r["p"]
        if p < 0: ref = g[0]
        elif p > 2: ref = g[2]
        elif p <= 1: ref = ref_hmorph(e, g[0], g[1], 0, 1, p)
        else: ref = ref_hmorph(e, g[1], g[2], 1, 2, p)
        P("HGRID p=%-4s max|c-ref|/max=%.2e" % (p, np.max(np.abs(A(r["c"]) - ref)) / ref.max()))

# ---------------- moment morph: properties ----------------
e = A(tpl["edges"]); ctr = 0.5 * (e[1:] + e[:-1]); wd = np.diff(e)
def mom(h):
    p = h / h.sum(); mu = (p * ctr).sum(); var = (p * ((ctr - mu)**2 + wd**2 / 12)).sum(); return mu, np.sqrt(var)
G = [A(tpl[k]) for k in ("g1", "g2", "g3")]; M = [mom(h) for h in G]
for r in rows:
    if r["t"] != "mmorph": continue
    if "err" in r: P("MMORPH %-22s nt=%d p=%-4s ERR %s" % (r["mode"], r["nt"], r["p"], r["err"])); continue
    c, d, fd = A(r["c"]), A(r["d"]), A(r["fd"]); p = r["p"]; nt = r["nt"]; gv = [0.0, 1.0, 2.0][:nt]
    mu, sg = mom(c) if c.sum() > 0 else (np.nan, np.nan)
    # expected interpolated moments for Linear inside the grid
    s = ""
    if p in gv:
        k = gv.index(p); s = " anchor max|c-tpl|/max=%.2e" % (np.max(np.abs(c - G[k])) / G[k].max())
    if r["mode"] == "Linear" and 0 <= p <= gv[-1]:
        k = min(int(p), nt - 2); t = p - k
        mue = (1-t)*M[k][0] + t*M[k+1][0]; sge = (1-t)*M[k][1] + t*M[k+1][1]; Ie = (1-t)*G[k].sum() + t*G[k+1].sum()
        s += " mean-lin=%.1e sigma-lin=%.1e integral-lin=%.1e" % (mu - mue, sg - sge, c.sum() - Ie)
    dd = np.max(np.abs(d - fd)) / max(np.max(np.abs(d)), 1e-300)
    P("MMORPH %-22s nt=%d p=%-4s integral=%.6f mean=%.5f sigma=%.5f min(c)=%+.2e dFD=%.1e%s" % (r["mode"], nt, p, c.sum(), mu, sg, c.min(), dd, s))
for r in rows:
    if r["t"] in ("mm_unsorted", "mm_dup", "spline_dup"): P(r["t"], r["r"])

# ---------------- Spline1D vs scipy ----------------
for r in rows:
    if r["t"] != "spline": continue
    if "err" in r: P("SPLINE", r["set"], r["kind"], "ERR", r["err"]); continue
    xs, ys, q, v, dv = (A(r[k]) for k in ("xs", "ys", "q", "v", "dv"))
    k = r["kind"]; n = len(xs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if k == "natural": s = CubicSpline(xs, ys, bc_type="natural")
            elif k == "clamped": s = CubicSpline(xs, ys, bc_type=((1, 0.5), (1, -0.25)))
            elif k == "notaknot": s = CubicSpline(xs, ys, bc_type="not-a-knot")
            elif k == "akima": s = Akima1DInterpolator(xs, ys, extrapolate=True) if n > 2 else None
            elif k == "pchip": s = PchipInterpolator(xs, ys)
        except Exception as ex:
            s = None; P("SPLINE", r["set"], k, "scipy refused:", ex)
    if s is None and n == 2:
        sv = ys[0] + (ys[1]-ys[0])/(xs[1]-xs[0])*(q-xs[0]); sd = np.full_like(q, (ys[1]-ys[0])/(xs[1]-xs[0]))
    elif s is None: continue
    else: sv, sd = s(q), s(q, 1)
    scale = max(np.max(np.abs(ys)), 1)
    c1 = np.max(np.abs(A(r["dl"]) - A(r["dr"])))
    c2 = np.max(np.abs(A(r["d2l"])[1:-1] - A(r["d2r"])[1:-1])) if n > 2 else 0
    mono = ""
    if np.all(np.diff(ys) >= 0): mono = " monotone_violation=%.1e" % max(0, -np.min(np.diff(v[:401])))
    ext = np.array(r["ext"], float); ex = A(r["ext_x"])
    lo, hi = xs[0], xs[-1]
    # expected Linear and Clamp from the scipy interpolant's end values/slopes; Polynomial = scipy extrapolate
    if s is not None:
        yl, yr, sl, sr = s(lo), s(hi), s(lo, 1), s(hi, 1)
        lin = np.where(ex < lo, yl + sl*(ex-lo), yr + sr*(ex-hi)); clamp = np.where(ex < lo, yl, yr); poly = s(ex)
        e_ext = "ext lin=%.1e clamp=%.1e poly=%.1e" % (np.max(np.abs(ext[0]-lin)), np.max(np.abs(ext[2]-clamp)), np.max(np.abs(ext[4]-poly)))
    else: e_ext = ""
    P("SPLINE %-14s %-9s max|v-scipy|/scale=%.1e max|dv-scipy'|/scale=%.1e C1 jump=%.1e C2 jump=%.1e%s %s" % (
        r["set"], k, np.max(np.abs(v - sv)) / scale, np.max(np.abs(dv - sd)) / scale, c1, c2, mono, e_ext))

# ---------------- SplineND vs scipy RBFInterpolator ----------------
kmap = {"thin_plate_spline": ("thin_plate_spline", 1.0), "cubic": ("cubic", 1.0), "gaussian": ("gaussian", 1/1.5), "multiquadric": ("multiquadric", 1/0.7)}
for r in rows:
    if r["t"] == "rbf":
        if "err" in r: P("RBF ndim=%d %s poly=%s ERR %s" % (r["ndim"], r["kernel"], r["poly"], r["err"])); continue
        nr = np.max(np.abs(A(r["node_resid"])))
        s = ""
        if not r["rescale"]:
            kn, eps = kmap[r["kernel"]]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ip = RBFInterpolator(np.array(r["pts"]), A(r["vals"]), kernel=kn, epsilon=eps, degree=1 if r["poly"] else -1)
                s = " max|f-scipy|=%.1e" % np.max(np.abs(ip(np.array(r["qs"])) - A(r["qv"])))
            except Exception as ex:
                s = " scipy refused: %s" % str(ex)[:80]
        P("RBF ndim=%d %-17s poly=%-5s rescale=%-5s node_resid=%.1e grad_fd=%.1e%s" % (r["ndim"], r["kernel"], r["poly"], r["rescale"], nr, r["grad_fd_err"], s))
    elif r["t"] == "rbf_sing":
        if "err" in r: P("RBF_SING %-15s %-17s poly=%-5s ERR %s" % (r["tag"], r["kernel"], r["poly"], r["err"])); continue
        nr = A(r["node_resid"])
        P("RBF_SING %-15s %-17s poly=%-5s max|node resid|=%.2e resid(dup pair)=[%.2e, %.2e] f(0.45,0.5)=%.4g" % (r["tag"], r["kernel"], r["poly"], np.max(np.abs(nr)), nr[4], nr[-1], r["f_mid"]))
    elif r["t"] == "rbf_cond":
        P("RBF_COND m=%-4d %-17s %s" % (r["m"], r["kernel"], r.get("err") or "worst_node=%.1e worst_mid=%.1e" % (r["worst_node"], r["worst_mid"])))
