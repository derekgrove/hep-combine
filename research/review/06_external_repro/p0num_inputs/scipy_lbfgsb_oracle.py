# Oracle for REV-NUM-04: scipy's L-BFGS-B (Fortran v3.0, with GCP) on the problems of ext_p0num_lbfgs.rs, with the
# settings combine-fit's fit uses (m=10, ftol=1e-15, gtol=1e-9, maxiter=20000, maxfun=50000).
import numpy as np, scipy
from scipy.optimize import minimize
opt = dict(maxcor=10, ftol=1e-15, gtol=1e-9, maxiter=20000, maxfun=50000)
def pg(x, g, b):
    lo = np.array([l if l is not None else -np.inf for l, _ in b]); hi = np.array([h if h is not None else np.inf for _, h in b])
    return np.max(np.abs(np.clip(x - g, lo, hi) - x))
def rep(name, fg, x0, b):
    r = minimize(fg, np.array(x0, float), jac=True, method="L-BFGS-B", bounds=b, options=opt)
    print(f"{name}: it={r.nit} nfev={r.nfev} f={r.fun:.12e} pg={pg(r.x, r.jac, b):.3e} msg={r.message!r} x[..6]={np.array2string(r.x[:6], precision=6)}")
print("scipy", scipy.__version__)
for k in (1e6, 1e12, 1e15, 1e16, 1e18, 1e20):
    rep(f"P1 kappa={k:g}", lambda x, k=k: (0.5 * (k * x[0] ** 2 + x[1] ** 2), np.array([k * x[0], x[1]])), [1 / np.sqrt(k), 1.0], [(None, None)] * 2)
for k in (1e12, 1e16, 1e18):
    def f(x, k=k):
        u, v = (x[0] + x[1]) / np.sqrt(2), (x[0] - x[1]) / np.sqrt(2)
        return 0.5 * (k * u * u + v * v), np.array([(k * u + v) / np.sqrt(2), (k * u - v) / np.sqrt(2)])
    rep(f"P1b kappa={k:g}", f, [1 + 1 / np.sqrt(k), -1.0], [(None, None)] * 2)
def p2(x):
    nu = 1e6 * x[0]
    return nu - 1000010.0 * np.log(nu) + x[1:].sum(), np.concatenate([[1e6 - 1000010.0 / x[0]], np.ones(5)])
b2 = [(0, 20)] + [(0, 10)] * 5
rep("P2 L1", p2, [1, 2e-12, 1e-3, 1e-3, 1e-3, 1e-3], b2)
rep("P2 L2", p2, [1, 2e-12, 1e-6, 1e-5, 1e-4, 1e-3], b2)
def p3(x):
    return 1e7 + ((x[:100] + 1) ** 2).sum() + ((x[100:] - 5) ** 2).sum(), np.concatenate([2 * (x[:100] + 1), 2 * (x[100:] - 5)])
rep("P3", p3, list(1e-14 * np.arange(1, 101)) + [0] * 5, [(0, None)] * 100 + [(None, None)] * 5)
