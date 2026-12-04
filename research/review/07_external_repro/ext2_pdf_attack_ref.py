# Continuum reference for examples/pdf_attack.rs: median expected limit, blind, b-only Asimov = smooth b(x),
# nuisances profiled: q_A(r) = 2 * min_theta [ NLL(r, theta) - NLL(0, theta0) ] (+ constraint terms),
# median where sqrt(q_A) = Phi^-1(0.975).  scipy quad (epsrel 1e-12) with peak breakpoints.
import sys, numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar, brentq
from scipy.stats import norm
import os
lo, hi, lam0 = float(os.environ.get("LO",100)), float(os.environ.get("HI",1000)), float(os.environ.get("LAM",-0.004))
def pnorm_exp(lam): return lambda x: lam*np.exp(lam*x)/(np.exp(lam*hi)-np.exp(lam*lo))
def gauss(m, s):
    Z = norm.cdf((hi-m)/s) - norm.cdf((lo-m)/s)
    return lambda x: norm.pdf(x, m, s)/Z
def setup(sigma, mean, beff):
    pb = abs(lam0)*np.exp(lam0*mean)/(np.exp(lam0*lo)-np.exp(lam0*hi))
    NB = beff/(2*np.sqrt(np.pi)*sigma*pb); S = np.sqrt(beff); return NB, S
def dnll(r, m, s, lam, NB, S):
    b0 = pnorm_exp(lam0); b1 = pnorm_exp(lam); sg = gauss(m, s)
    f = lambda x: NB*b0(x)*np.log(b1(x)/b0(x) + r*S*sg(x)/(NB*b0(x))) if lam != lam0 else NB*b0(x)*np.log1p(r*S*sg(x)/(NB*b0(x)))
    pts = sorted(set([min(max(m+k*s, lo), hi) for k in (-40,-12,-6,-3,-1,0,1,3,6,12,40)]))
    I = quad(f, lo, hi, points=pts, limit=2000, epsabs=0, epsrel=1e-13)[0]
    return r*S - I
def median(qfun, guess=2.0):
    t = norm.ppf(0.975)
    return brentq(lambda r: np.sqrt(max(qfun(r), 0)) - t, 0.05, 200, xtol=1e-12)
mode, sigma, mean, beff = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
arg = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
NB, S = setup(sigma, mean, beff)
if mode == "fixed":
    q = lambda r: 2*dnll(r, mean, sigma, lam0, NB, S)
elif mode == "mhfree":
    def q(r):
        a0 = float(os.environ.get("MHLO", mean-arg)); b0 = float(os.environ.get("MHHI", mean+arg)); ng = int(os.environ.get("NG", 41))
        grid = np.linspace(a0, b0, ng); v = [2*dnll(r, m, sigma, lam0, NB, S) for m in grid]
        k = int(np.argmin(v)); a, b = grid[max(k-1,0)], grid[min(k+1,ng-1)]
        res = minimize_scalar(lambda m: 2*dnll(r, m, sigma, lam0, NB, S), bounds=(a, b), method="bounded", options={"xatol":1e-9})
        return min(res.fun, min(v))
elif mode == "mhcon":
    def q(r):
        f = lambda m: 2*dnll(r, m, sigma, lam0, NB, S) + ((m-mean)/arg)**2
        grid = np.linspace(mean-10*arg, mean+10*arg, 81); v = [f(m) for m in grid]; k = int(np.argmin(v))
        res = minimize_scalar(f, bounds=(grid[max(k-1,0)], grid[min(k+1,80)]), method="bounded", options={"xatol":1e-9})
        return min(res.fun, min(v))
elif mode == "lamfree":
    def q(r):
        res = minimize_scalar(lambda l: 2*dnll(r, mean, sigma, l, NB, S), bounds=(lam0-2e-3, lam0+2e-3), method="bounded", options={"xatol":1e-12})
        return res.fun
elif mode == "resnuis":
    def q(r):
        res = minimize_scalar(lambda th: 2*dnll(r, mean, sigma*(1+arg*th), lam0, NB, S) + th*th, bounds=(-5, 5), method="bounded", options={"xatol":1e-10})
        return res.fun
med = median(q)
# also +2 sigma band in the same convention for the bands-check rows: sqrt(q)=Phi^-1(1-0.05*Phi(2))+2
qs = q(2.0) if os.environ.get("MHLO") else float("nan")
print("q_A(r=2)=%.6f" % qs)
print("REF mode=%s sigma=%g mean=%g beff=%g arg=%g median=%.8f" % (mode, sigma, mean, beff, arg, med))
