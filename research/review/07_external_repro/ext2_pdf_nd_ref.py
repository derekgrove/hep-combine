# Continuum median expected limit for examples/pdf_nd.rs 2D cases (r only free, no nuisances):
# q_A(r) = 2 IntInt [ r s - b log1p(r s / b) ] dx dy, median where sqrt(q_A) = 1.959964.
import sys, numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm
doms = [(100., 200., -0.02), (0., 200., -0.01)]
rf, mx, my = map(float, sys.argv[1:4]); S, NB = 100., 1e5
def g(k, m):
    lo, hi, _ = doms[k]; s = rf*(hi-lo); Z = norm.cdf((hi-m)/s)-norm.cdf((lo-m)/s)
    return (lambda x: norm.pdf(x, m, s)/Z), s
def e(k):
    lo, hi, l = doms[k]; return lambda x: l*np.exp(l*x)/(np.exp(l*hi)-np.exp(l*lo))
gx, sx = g(0, mx); gy, sy = g(1, my); ex, ey = e(0), e(1)
def pts(k, m, s):
    lo, hi, _ = doms[k]; return sorted(set(min(max(m+j*s, lo), hi) for j in (-40,-10,-5,-2,-1,0,1,2,5,10,40)))
def q(r):
    def inner(x):
        bx, sxv = NB*ex(x), S*gx(x)
        f = lambda y: r*sxv*gy(y) - bx*ey(y)*np.log1p(r*sxv*gy(y)/(bx*ey(y)))
        return quad(f, 0, 200, points=pts(1, my, sy), limit=500, epsabs=0, epsrel=1e-12)[0]
    return 2*quad(inner, 100, 200, points=pts(0, mx, sx), limit=500, epsabs=0, epsrel=1e-11)[0]
t = norm.ppf(0.975)
print("REF2D res=%g means=[%g, %g] median=%.8f" % (rf, mx, my, brentq(lambda r: np.sqrt(q(r)) - t, 1e-3, 50, xtol=1e-10)))
