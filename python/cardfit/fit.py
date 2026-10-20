"""Maximum-likelihood fit of a Model: minimise the NLL over the free parameters, then the Hessian for errors.

Steps, each reported:
  1. L-BFGS-B with the analytic gradient, from the initial values;
  2. Newton steps with the Hessian (finite differences of the analytic gradient) until the estimated distance
     to the minimum (EDM = g^T H^-1 g / 2) is below the tolerance;
  3. errors from the inverse Hessian; the Hessian's eigenvalues are kept, since a near-zero eigenvalue is a
     direction the data cannot constrain, and its eigenvector says which parameters make it up.
"""
from dataclasses import dataclass
import time

import numpy as np
from scipy.optimize import minimize


@dataclass
class FitResult:
    names: list
    values: np.ndarray
    errors: np.ndarray
    covariance: np.ndarray
    nll: float
    edm: float
    converged: bool
    message: str
    seconds: float
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    warnings: list
    point: np.ndarray = None        # every parameter of the model at the result (fixed ones included)
    at_bound: list = None           # free parameters that ended on a bound (their error is the Hessian's, as Hesse)

    def table(self, top=None):
        order = np.argsort(-np.abs(self.values)) if top else range(len(self.names))
        rows = [f"{self.names[i]:40s} {self.values[i]:+10.4f} ± {self.errors[i]:.4f}" for i in order]
        return "\n".join(rows[:top] if top else rows)

    def weakest_directions(self, n=3, show=4):
        """The n least-constrained directions: eigenvalue, and the parameters with the largest weights."""
        out = []
        for j in np.argsort(self.eigenvalues)[:n]:
            v = self.eigenvectors[:, j]
            parts = ", ".join(f"{v[i]:+.2f} {self.names[i]}" for i in np.argsort(-np.abs(v))[:show])
            out.append(f"eigenvalue {self.eigenvalues[j]:.3g}: {parts}")
        return "\n".join(out)


def find_minima(model, fixed=None, starts=20, seed=1, spread=1.0, log=print):
    """Fit from the initial point and from `starts` random points (nuisances drawn from N(0, spread)); return
    the distinct minima found, best first, each with how many starts reached it. More than one means the
    likelihood is multimodal and a single fit may stop in the wrong one."""
    rng = np.random.default_rng(seed)
    quiet = lambda *a: None                                                     # noqa: E731
    found = []
    for s in range(starts + 1):
        start = np.array(model.initial, float)
        if s:
            start[: model.n_lnn] = rng.normal(0, spread, model.n_lnn)
        r = fit(model, fixed=fixed, start=start, log=quiet)
        for m in found:
            if abs(m["result"].nll - r.nll) < 1e-3:
                m["starts"] += 1
                break
        else:
            found.append({"result": r, "starts": 1})
    found.sort(key=lambda m: m["result"].nll)
    best = found[0]["result"].nll
    log(f"minima from {starts + 1} starts: {len(found)}")
    for m in found:
        r = m["result"]
        log(f"  NLL {r.nll - best:+10.4f}  reached {m['starts']:3d}x  {'converged' if r.converged else r.message}")
    return found


def hessian(f_grad, x, step=1e-5, lo=None, hi=None):
    """Finite differences of the analytic gradient: central, or one-sided next to a bound (the likelihood may
    not exist beyond it, e.g. a negative signal strength)."""
    n = len(x)
    lo = np.full(n, -np.inf) if lo is None else lo
    hi = np.full(n, np.inf) if hi is None else hi
    H = np.zeros((n, n))
    g0 = None
    for i in range(n):
        e = np.zeros(n)
        e[i] = step
        if x[i] - step < lo[i]:
            g0 = f_grad(x) if g0 is None else g0
            H[:, i] = (f_grad(x + e) - g0) / step
        elif x[i] + step > hi[i]:
            g0 = f_grad(x) if g0 is None else g0
            H[:, i] = (g0 - f_grad(x - e)) / step
        else:
            H[:, i] = (f_grad(x + e) - f_grad(x - e)) / (2 * step)
    return 0.5 * (H + H.T)


def fit(model, fixed=None, start=None, tolerance=1e-6, max_newton=50, log=print):
    """fixed: {parameter name: value}. Returns a FitResult for the free parameters."""
    t0 = time.time()
    fixed = fixed or {}
    for name in fixed:
        if name not in model.names:
            raise ValueError(f"cannot fix {name}: no such parameter")
    full = np.array(model.initial if start is None else start, float)
    for name, value in fixed.items():
        full[model.names.index(name)] = value
    free = np.array([n not in fixed for n in model.names])
    names = [n for n, f in zip(model.names, free) if f]
    bounds = [b for b, f in zip(model.bounds, free) if f]

    def expand(x):
        p = full.copy()
        p[free] = x
        return p

    def fg(x):
        v, g = model.nll_and_grad(expand(x))
        return v, g[free]

    def grad(x):
        return fg(x)[1]

    x = full[free]
    log(f"fit: {len(names)} free parameters, {len(fixed)} fixed ({', '.join(f'{k}={v:g}' for k, v in fixed.items())})")
    if not len(x):                                          # nothing to fit: the NLL at the given point
        e = np.zeros((0, 0))
        return FitResult([], x, x, e, fg(x)[0], 0.0, True, "converged (no free parameters)", time.time() - t0,
                         np.zeros(0), e, model.warnings(full), point=full, at_bound=[])
    res = minimize(fg, x, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 20000, "maxfun": 50000, "ftol": 1e-15, "gtol": 1e-9})
    x = res.x
    log(f"  L-BFGS-B: {res.nit} iterations, NLL {res.fun:.6f}, {res.message}")

    lo = np.array([b[0] if b[0] is not None else -np.inf for b in bounds])
    hi = np.array([b[1] if b[1] is not None else np.inf for b in bounds])
    edm, H = np.inf, None
    # Newton steps on the parameters that are not held at a bound (a parameter on its bound whose gradient points
    # outwards stays there, as in L-BFGS-B's active set)
    for it in range(max_newton):
        g = grad(x)
        H = hessian(grad, x, lo=lo, hi=hi)
        held = ((x <= lo + 1e-12) & (g > 0)) | ((x >= hi - 1e-12) & (g < 0))
        move = ~held
        step = np.zeros_like(x)
        try:
            step[move] = np.linalg.solve(H[np.ix_(move, move)], g[move])
        except np.linalg.LinAlgError:
            log("  Newton: singular Hessian, stopping")
            break
        edm = 0.5 * float(g[move] @ step[move])
        if edm < tolerance:
            break
        new, f_old = np.clip(x - step, lo, hi), fg(x)[0]
        scale = 1.0
        while fg(new)[0] > f_old and scale > 1e-4:          # backtrack if a full step goes uphill
            scale /= 2
            new = np.clip(x - scale * step, lo, hi)
        x = new
    log(f"  Newton: {it + 1} step(s), EDM {edm:.3g}")

    held = ((x <= lo + 1e-12) & (grad(x) > 0)) | ((x >= hi - 1e-12) & (grad(x) < 0))
    eigval, eigvec = np.linalg.eigh(H)
    free_eig = np.linalg.eigvalsh(H[np.ix_(~held, ~held)]) if (~held).any() else np.array([1.0])
    converged = edm < tolerance and free_eig.min() > 0
    try:
        cov = np.linalg.inv(H)
        errors = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        cov, errors = np.full_like(H, np.nan), np.full(len(x), np.nan)
    message = "converged" if converged else ("Hessian not positive definite" if free_eig.min() <= 0 else "EDM above tolerance")
    if held.any():
        message += " (" + ", ".join(n for n, h in zip(names, held) if h) + " at a bound)"
    seconds = time.time() - t0
    log(f"  {message}; NLL {fg(x)[0]:.6f}; smallest Hessian eigenvalue {eigval.min():.3g}; {seconds:.1f} s")
    warnings = model.warnings(expand(x))
    for w in warnings:
        log(f"  WARNING: {w}")
    if warnings and converged is False and eigval.min() <= 0:
        message += " (at a likelihood kink, see warnings)"
    return FitResult(names, x, errors, cov, fg(x)[0], edm, converged, message, seconds, eigval, eigvec, warnings,
                     point=expand(x), at_bound=[n for n, h in zip(names, held) if h])
