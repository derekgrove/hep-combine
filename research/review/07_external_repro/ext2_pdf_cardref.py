# Exact asymptotic CLs expected limits (blind, b-only Asimov, r only free, no nuisances) for the
# eight Round-1 live cards. q_A(r) = 2 * Int [ r s(x) - b(x) log1p(r s(x)/b(x)) ] dx (continuous, exact),
# band N: sqrt(q_A(r)) = Phi^-1(1 - 0.05*Phi(N)) + N.  mpmath quad at 30 digits with peak breakpoints.
import mpmath as mp
mp.mp.dps = 30
from scipy.stats import norm
def gauss_norm(m, s, lo, hi):
    c = lambda x: mp.ncdf((x - m) / s)
    Z = c(hi) - c(lo)
    return lambda x: mp.npdf(x, m, s) / Z
def expo_norm(k, lo, hi):
    Z = (mp.e**(k*hi) - mp.e**(k*lo)) / k
    return lambda x: mp.e**(k*x) / Z
def limits(S, NB, sig, bkg, lo, hi, pts):
    def qA(r):
        f = lambda x: r*S*sig(x) - NB*bkg(x)*mp.log1p(r*S*sig(x)/(NB*bkg(x)))
        return 2*mp.quad(f, [lo] + sorted(pts) + [hi])
    out = {}
    for N in (-2, -1, 0, 1, 2):
        t = norm.ppf(1 - 0.05*norm.cdf(N)) + N
        r = mp.findroot(lambda r: mp.sqrt(qA(r)) - t, 2.0)
        out[N] = float(r)
    return out
lo, hi, k = 100., 1000., -0.004
def pts_for(m, s):
    return [m + j*s for j in (-30,-12,-8,-5,-3,-2,-1,0,1,2,3,5,8,12,30) if lo < m + j*s < hi]
cards = {}
for tag, m, s, nb in [("N1", 493.890625, .5, 6631190.372), ("N2", 507.8125, .5, None), ("N4", 493.890625, .5, None)]:
    pass
import re, sys, os
d = sys.argv[1]
def rates(tag):
    txt = open(os.path.join(d, "card_%s.txt" % tag)).read()
    r = re.search(r"^rate\s+(\S+)\s+(\S+)", txt, re.M)
    return float(r.group(1)), float(r.group(2))
spec = {"N1": (100,1000,-0.004,493.890625,0.5,None), "N2": (100,1000,-0.004,507.8125,0.5,None),
        "N3": (100,1000,-0.004,493.890625,0.5,None), "N4": (100,1000,-0.004,493.890625,0.5,None),
        "H1": (100,180,-0.03,125.0,1.5,None),
        "C1": (100,1000,-0.004,508.16406,3.0,"add"), "C2": (100,1000,-0.004,504.64844,3.0,"add"),
        "C3": (100,1000,-0.004,505.35156,2.0,"add")}
for tag in ["H1","N1","N2","N3","N4","C1","C2","C3"]:
    lo, hi, k, m, s, kind = spec[tag]
    S, NB = rates(tag)
    bkg = expo_norm(k, lo, hi)
    if kind == "add":
        g1, g2 = gauss_norm(m, s, lo, hi), gauss_norm(m, 3*s, lo, hi)
        sig = lambda x, g1=g1, g2=g2: 0.7*g1(x) + 0.3*g2(x)
        pts = pts_for(m, s) + pts_for(m, 3*s)
    else:
        sig = gauss_norm(m, s, lo, hi); pts = pts_for(m, s)
    L = limits(S, NB, sig, bkg, lo, hi, set(pts))
    print("%s exact: -2s %.4f  -1s %.4f  median %.6f  +1s %.4f  +2s %.4f" % (tag, L[-2], L[-1], L[0], L[1], L[2]))
