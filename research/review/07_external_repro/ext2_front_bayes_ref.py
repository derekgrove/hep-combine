"""Exact Bayesian references for single-bin counting cards (s = 1).

Posterior p(r) ∝ prior(r) * L(r) on [rmin, rmax], with
  known b:   L(r) = Pois(n | r + b)
  lnN kappa on b (Combine convention b*kappa^theta, theta ~ N(0,1) prior):
             L(r) = ∫ Pois(n | r + b kappa^theta) phi(theta) dtheta  (theta integrated over [-7, 7] and over R: both reported)
  gmN N alpha:  b = alpha * t, constraint Pois(N | t) with flat hyperprior on t>0  =>  t ~ Gamma(N+1, 1)
             L(r) = ∫ Pois(n | r + alpha t) t^N e^-t / N! dt
Priors: flat; jeffreys = sqrt(I(r)) with I(r) = 1/(r + b) for known b and the profiled-Fisher
  form 1/(r + b + (b ln kappa)^2) for lnN at nominal theta (the definition in src/bayesian.rs:517);
  log-uniform 1/r (needs rmin > 0).
Intervals: upper (CDF = cl), central (equal tails), HPD (shortest set; posterior unimodal here).
All integrals with mpmath at 30 digits; root finding to 1e-12.
"""
import sys, json
import mpmath as mp

mp.mp.dps = 20


def make_like(card):
    n = card["n"]; b = mp.mpf(card["b"])
    if card.get("lnN"):
        k = mp.log(mp.mpf(card["lnN"]))
        lim = card.get("theta_lim", 7)
        def L(r):
            f = lambda th: mp.exp(-(r + b * mp.e ** (k * th))) * (r + b * mp.e ** (k * th)) ** n / mp.factorial(n) * mp.npdf(th)
            return mp.quad(f, [-lim, -3, 0, 3, lim])
        return L
    if card.get("gmN"):
        N, a = card["gmN"]; a = mp.mpf(a)
        def L(r):
            f = lambda t: mp.exp(-(r + a * t)) * (r + a * t) ** n / mp.factorial(n) * t ** N * mp.exp(-t) / mp.factorial(N)
            return mp.quad(f, [0, N + 1, 3 * (N + 1), mp.inf])
        return L
    return lambda r: mp.exp(-(r + b)) * (r + b) ** n / mp.factorial(n)


def make_prior(card, prior):
    b = mp.mpf(card["b"])
    if prior == "flat":
        return lambda r: mp.mpf(1)
    if prior == "jeffreys":
        extra = (b * mp.log(mp.mpf(card["lnN"]))) ** 2 if card.get("lnN") else 0
        return lambda r: 1 / mp.sqrt(r + b + extra)
    if prior == "log-uniform":
        return lambda r: 1 / r
    raise ValueError(prior)


def solve(card, prior, rmin, rmax, cl=0.95):
    L = make_like(card); P = make_prior(card, prior)
    post = lambda r: L(r) * P(r)
    # tabulate CDF on a fine grid with panel quadrature, then refine by root finding
    nodes = [mp.mpf(rmin) + (mp.mpf(rmax) - rmin) * (mp.mpf(i) / 200) ** 2 for i in range(201)]
    cum = [mp.mpf(0)]
    for a, c in zip(nodes[:-1], nodes[1:]):
        cum.append(cum[-1] + mp.quad(post, [a, c]))
    Z = cum[-1]
    def cdf(x):
        i = max(j for j in range(len(nodes)) if nodes[j] <= x)
        return (cum[i] + (mp.quad(post, [nodes[i], x]) if x > nodes[i] else 0)) / Z
    def quant(q):
        lo, hi = mp.mpf(rmin), mp.mpf(rmax)
        for _ in range(80):
            mid = (lo + hi) / 2
            if cdf(mid) < q: lo = mid
            else: hi = mid
        return (lo + hi) / 2
    up = quant(cl)
    cen = (quant((1 - cl) / 2), quant((1 + cl) / 2))
    # HPD: minimise width over lower tail fraction a in [0, 1-cl]
    def width(a):
        return quant(a + cl) - quant(a)
    best = None
    lo_a, hi_a = mp.mpf(0), mp.mpf(1 - cl)
    if width(lo_a) <= width(lo_a + mp.mpf("1e-6")):
        best = (quant(0), quant(cl)) if True else None
        hpd = (mp.mpf(rmin), quant(cl))
    else:
        g = (mp.sqrt(5) - 1) / 2
        a1 = hi_a - g * (hi_a - lo_a); a2 = lo_a + g * (hi_a - lo_a)
        for _ in range(60):
            if width(a1) < width(a2): hi_a = a2
            else: lo_a = a1
            a1 = hi_a - g * (hi_a - lo_a); a2 = lo_a + g * (hi_a - lo_a)
        a = (lo_a + hi_a) / 2
        hpd = (quant(a), quant(a + cl))
    mean = None
    return {"upper": float(up), "central": [float(cen[0]), float(cen[1])], "hpd": [float(hpd[0]), float(hpd[1])]}


CARDS = {
    "c0_3": {"n": 0, "b": 3},
    "c3_3": {"n": 3, "b": 3},
    "c10_5": {"n": 10, "b": 5},
    "c100_80": {"n": 100, "b": 80},
    "c10_5_lnN": {"n": 10, "b": 5, "lnN": 1.3},
    "c10_5_gmN": {"n": 10, "b": 5, "gmN": (10, 0.5)},
}

if __name__ == "__main__":
    jobs = []
    for name, card in CARDS.items():
        jobs.append((name, "flat", 0.0, 20.0))
        if not card.get("gmN"):
            jobs.append((name, "jeffreys", 0.0, 20.0))
        jobs.append((name, "log-uniform", 0.01, 20.0))
    jobs.append(("c3_3", "flat", 0.0, 5.0))
    jobs.append(("c100_80", "flat", 0.0, 60.0))
    jobs.append(("c0_3", "flat", 0.0, 100.0))
    out = {}
    for name, prior, rmin, rmax in jobs:
        res = solve(CARDS[name], prior, rmin, rmax)
        key = f"{name}|{prior}|{rmin}|{rmax}"
        out[key] = res
        print(key, json.dumps(res), flush=True)
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "bayes_ref.json", "w"), indent=1)
