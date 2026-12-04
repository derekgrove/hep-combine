# Independent mpmath reference for ExoticConstraint nll/grad: unnormalised density written from the
# documented formula, normalisation by mpmath quadrature over the support (NOT the closed form in the code).
import sys, re, mpmath as mp
mp.mp.dps = 50
def kv(l, k):
    m = re.search(r"\b%s=(\S+)" % k, l); return mp.mpf(m.group(1)) if m else None
cache = {}
def model(kind, l):
    if kind == "gmM":
        d = kv(l, "delta"); k = 1/d**2; th = d**2
        f = lambda x: x**(k-1)*mp.e**(-x/th) if x > 0 else mp.mpf(0)
        sup = (mp.mpf(0), mp.inf); pts = [0, k*th, mp.inf]
        # closed form Gamma(k) theta^k (quadrature is unreliable for the x^(k-1) singularity at k << 1);
        # cross-checked by quadrature with the substitution x = u^(1/k) below
        Z = mp.gamma(k)*th**k
        Zq = mp.quad(lambda u: mp.e**(-(u**(1/k))/th)/k, [0, 1, mp.inf]) if k < 1 else None
        if Zq is not None: print("gmM delta=%s Z closed=%s quad(subst)=%s" % (d, mp.nstr(Z, 15), mp.nstr(Zq, 15)))
        lnf = lambda x: (k-1)*mp.log(x) - x/th
        return lnf, Z, sup
    if kind == "trG":
        m, s, lo, hi = kv(l,"mean"), kv(l,"sigma"), kv(l,"lo"), kv(l,"hi")
        lnf = lambda x: -((x-m)/s)**2/2
        # normalisation by quadrature of exp(lnf - lnf_max) on [lo, hi]
        xm = min(max(m, lo), hi); c = lnf(xm)
        Z = mp.quad(lambda x: mp.e**(lnf(x) - c), [lo, xm, hi]) * mp.e**c
        return lnf, Z, (lo, hi)
    if kind == "unif":
        lo, hi = kv(l,"lo"), kv(l,"hi")
        return (lambda x: mp.mpf(0)), mp.quad(lambda x: 1, [lo, hi]), (lo, hi)
    if kind == "dFD":
        c, w = kv(l,"center"), kv(l,"width")
        lnf = lambda x: -mp.log1p(mp.e**((x-c)/w))
        Z = mp.quad(lambda x: mp.e**lnf(x), [0] + ([c] if c > 0 else []) + [max(c,0)+60*w, mp.inf])
        return lnf, Z, (mp.mpf(0), mp.inf)
    if kind == "dFD2":
        lo, hi, w = kv(l,"lo"), kv(l,"hi"), kv(l,"width")
        lnf = lambda x: -mp.log1p(mp.e**((lo-x)/w)) - mp.log1p(mp.e**((x-hi)/w))
        Z = mp.quad(lambda x: mp.e**lnf(x), [-mp.inf, lo-60*w, lo, hi, hi+60*w, mp.inf])
        return lnf, Z, (-mp.inf, mp.inf)
worst = {}
for l in open(sys.argv[1]):
    if not l.startswith("PT"): continue
    kind = l.split()[1]; key = l.split(" x=")[0]
    if key not in cache: cache[key] = model(kind, l)
    lnf, Z, (lo, hi) = cache[key]
    x = kv(l, "x"); nll = l.split("nll=")[1].split()[0]; gr = float(kv(l,"grad")); fd = float(kv(l,"fd"))
    inside = lo <= x <= hi and not (kind == "gmM" and x <= 0)
    if not inside:
        print("%-80s x=%-12.5g OUTSIDE  nll=%s" % (key[3:80], float(x), nll)); continue
    ref = -(lnf(x) - mp.log(Z))
    # analytic derivative reference by mpmath numerical differentiation
    gref = -mp.diff(lnf, x)
    if nll in ("inf", "NaN"):
        print("%-80s x=%-12.5g nll=%s  REF=%s  <-- non-finite inside support" % (key[3:80], float(x), nll, mp.nstr(ref, 12))); continue
    dn = abs(mp.mpf(nll) - ref)/max(1, abs(ref))
    dg = abs(gr - gref)/max(abs(gref), 1)
    dfd = abs(fd - gref)/max(abs(gref), 1)
    tag = "" if (dn < 1e-9 and dg < 1e-9) else "  <-- CHECK"
    print("%-80s x=%-12.5g rel|dnll|=%.2e rel|dgrad|=%.2e (fd vs ref %.1e) nll=%s ref=%s%s" % (key[3:80], float(x), float(dn), float(dg), float(dfd), nll[:12], mp.nstr(ref, 12), tag))
