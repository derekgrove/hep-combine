"""Fast exact references (scipy, Gauss-Hermite / Gauss-Laguerre-free adaptive quad), |error| < 1e-7 on limits.
Same conventions as ext2_front_bayes_ref.py (see its docstring): s=1; lnN: b*kappa^theta, theta~N(0,1) over R;
gmN N alpha: b = alpha*t, t ~ Gamma(N+1,1) (Poisson(N|t) constraint x flat hyperprior on t)."""
import json, sys, numpy as np
from scipy import integrate, optimize, special, stats
xh, wh = np.polynomial.hermite_e.hermegauss(160); wh = wh / np.sqrt(2 * np.pi)
def like(card):
    n, b = card["n"], card["b"]
    if card.get("lnN"):
        k = np.log(card["lnN"])
        def L(r):
            mu = r + b * np.exp(k * xh)
            return np.sum(wh * np.exp(n * np.log(mu) - mu - special.gammaln(n + 1)))
        return L
    if card.get("gmN"):
        N, a = card["gmN"]
        def L(r):
            f = lambda t: np.exp(n * np.log(r + a * t) - (r + a * t) - special.gammaln(n + 1) + stats.gamma.logpdf(t, N + 1))
            return integrate.quad(f, 0, np.inf, epsabs=0, epsrel=1e-12, limit=200)[0]
        return L
    return lambda r: np.exp(n * np.log(r + b) - (r + b) - special.gammaln(n + 1)) if (r + b) > 0 else (1.0 if n == 0 else 0.0)
def prior(card, p):
    if p == "flat": return lambda r: 1.0
    if p == "jeffreys":
        extra = (card["b"] * np.log(card["lnN"])) ** 2 if card.get("lnN") else 0.0
        return lambda r: 1 / np.sqrt(r + card["b"] + extra)
    return lambda r: 1 / r
def solve(card, p, rmin, rmax, cl=0.95):
    L, P = like(card), prior(card, p)
    f = lambda r: L(r) * P(r)
    edges = np.unique(np.concatenate([rmin + (rmax - rmin) * np.linspace(0, 1, 401) ** 2]))
    seg = np.array([integrate.quad(f, a, c, epsabs=0, epsrel=1e-12, limit=200)[0] for a, c in zip(edges[:-1], edges[1:])])
    cum = np.concatenate([[0], np.cumsum(seg)]); Z = cum[-1]
    def cdf(x):
        i = min(np.searchsorted(edges, x, side="right") - 1, len(edges) - 2)
        return (cum[i] + integrate.quad(f, edges[i], x, epsabs=0, epsrel=1e-12)[0]) / Z
    q = lambda a: optimize.brentq(lambda x: cdf(x) - a, rmin, rmax, xtol=1e-12) if 0 < a < 1 else (rmin if a <= 0 else rmax)
    up = q(cl); cen = (q((1 - cl) / 2), q((1 + cl) / 2))
    w = lambda a: q(a + cl) - q(a)
    res = optimize.minimize_scalar(w, bounds=(0, 1 - cl), method="bounded", options={"xatol": 1e-10})
    a = res.x if w(res.x) < w(0.0) else 0.0
    return {"upper": up, "central": list(cen), "hpd": [q(a) if a > 0 else rmin, q(a + cl)]}
CARDS = {"c0_3": {"n": 0, "b": 3}, "c3_3": {"n": 3, "b": 3}, "c10_5": {"n": 10, "b": 5}, "c100_80": {"n": 100, "b": 80},
         "c10_5_lnN": {"n": 10, "b": 5, "lnN": 1.3}, "c10_5_gmN": {"n": 10, "b": 5, "gmN": (10, 0.5)}}
jobs = [("c10_5_lnN", p, r0, 20.0) for p, r0 in [("flat", 0.0), ("jeffreys", 0.0), ("log-uniform", 0.01)]]
jobs += [("c10_5_gmN", p, r0, 20.0) for p, r0 in [("flat", 0.0), ("log-uniform", 0.01)]]
jobs += [("c3_3", "flat", 0.0, 5.0), ("c100_80", "flat", 0.0, 60.0), ("c0_3", "flat", 0.0, 100.0)]
jobs += [("c10_5", "flat", 0.0, 40.0), ("c100_80", "flat", 0.0, 80.0), ("c10_5_lnN", "flat", 0.0, 40.0), ("c10_5_gmN", "flat", 0.0, 40.0), ("c3_3", "flat", 0.0, 20.0)]
for name, p, r0, r1 in jobs:
    print(f"{name}|{p}|{r0}|{r1}", json.dumps(solve(CARDS[name], p, r0, r1)), flush=True)
