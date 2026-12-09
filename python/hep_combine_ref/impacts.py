"""Nuisance impacts on the signal strength, as `combineTool.py -M Impacts` computes them, written in its
impacts.json format (so Combine's plotImpacts.py reads it too).

1. The signal-plus-background fit, r free (>= 0 unless r_min is given): r_hat and its 68% interval, where the
   profile likelihood rises by 0.5.
2. For each other floating parameter theta: its 68% interval [theta_lo, theta_hi] from its own profile likelihood
   (MultiDimFit --algo impact), and r refitted with theta held at theta_lo and at theta_hi.
   impact_r = max(|r(theta_hi) - r_hat|, |r(theta_lo) - r_hat|).
Every fit starts from the nearest solution already found and from the best fit; the lower is kept.
"""
import numpy as np
from scipy.optimize import brentq

from .fit import fit


def _quiet(*args):
    pass


class _Scan:
    """The profile NLL in one parameter, remembering every solution."""

    def __init__(self, model, name, best):
        self.model, self.name, self.k = model, name, model.names.index(name)
        self.best = best
        self.solutions = {best.point[self.k]: best.point}

    def at(self, value):
        """The fit with the parameter held at value: from the nearest earlier solution and from the best fit, the
        lower kept (as in stats.Profile)."""
        near = min(self.solutions, key=lambda v: abs(v - value))
        res = fit(self.model, fixed={self.name: value}, start=self.solutions[near], log=_quiet)
        if near != self.best.point[self.k]:
            alt = fit(self.model, fixed={self.name: value}, start=self.best.point, log=_quiet)
            res = alt if alt.nll < res.nll else res
        self.solutions[value] = res.point
        return res

    def crossing(self, direction, step, level=0.5, lo=-np.inf, hi=np.inf):
        """The value on one side where NLL - NLL_min = level (or the bound, if it is reached first)."""
        x0 = self.best.point[self.k]
        f = lambda v: self.at(v).nll - self.best.nll - level            # noqa: E731
        a, b = x0, x0 + direction * step
        for _ in range(40):
            b = min(max(b, lo), hi)
            if f(b) > 0:
                return brentq(f, min(a, b), max(a, b), xtol=1e-6, rtol=1e-6)
            if b in (lo, hi):
                return b
            a, b = b, x0 + 2 * (b - x0)
        return b


def impacts(model, r_min=0.0, nuisances=None, expect_signal=None, log=print):
    """expect_signal: run on the Asimov dataset with r = expect_signal and nominal nuisances (Combine's -t -1
    --expectSignal), the usual 'expected impacts'."""
    poi = model.poi
    if expect_signal is not None:
        p = model.initial.copy()
        p[-1] = expect_signal
        p[: model.n_lnn] = model.gobs[: model.n_lnn]
        model = model.with_data(n_obs=model.bin_yields(p))
    m = model
    if r_min != 0.0:
        bounds = list(model.bounds)
        bounds[-1] = (r_min, None)
        m = model.with_data()
        m.bounds = bounds
    best = fit(m, log=_quiet)
    alt = fit(m, start=np.r_[m.initial[:-1], 0.0], log=_quiet)
    best = alt if alt.nll < best.nll else best
    k_r = m.names.index(poi)
    r_hat = best.point[k_r]
    i_r = best.names.index(poi)
    r_err = best.errors[i_r] if np.isfinite(best.errors[i_r]) and best.errors[i_r] > 0 else 1.0
    scan_r = _Scan(m, poi, best)
    r_lo = scan_r.crossing(-1, r_err, lo=m.bounds[-1][0] if m.bounds[-1][0] is not None else -np.inf)
    r_hi = scan_r.crossing(+1, r_err)
    log(f"best fit {poi} = {r_hat:.4g}  -{r_hat - r_lo:.4g} / +{r_hi - r_hat:.4g}")
    params = []
    names = nuisances or [n for n in best.names if n != poi]
    for name in names:
        k = m.names.index(name)
        i = best.names.index(name)
        s = m
        scan = _Scan(s, name, best)
        lo_b, hi_b = (m.bounds[k][0] if m.bounds[k][0] is not None else -np.inf,
                      m.bounds[k][1] if m.bounds[k][1] is not None else np.inf)
        err = best.errors[i] if np.isfinite(best.errors[i]) and best.errors[i] > 0 else 1.0
        t_lo = scan.crossing(-1, err, lo=lo_b, hi=hi_b)
        t_hi = scan.crossing(+1, err, lo=lo_b, hi=hi_b)
        r_at_lo = scan.at(t_lo).point[k_r]
        r_at_hi = scan.at(t_hi).point[k_r]
        constrained = k in m.constraint
        entry = {
            "name": name,
            "fit": [t_lo, float(best.point[k]), t_hi],
            "prefit": ([m.gobs[k] - m.constraint[k][1], m.gobs[k], m.gobs[k] + m.constraint[k][2]]
                       if constrained else [float(m.initial[k])] * 3),
            "type": "Gaussian" if constrained else "Unconstrained",
            "groups": [g for g, members in m.card.groups.items() if name in members],
            poi: [r_at_lo, r_hat, r_at_hi],
            f"impact_{poi}": max(abs(r_at_hi - r_hat), abs(r_at_lo - r_hat)),
        }
        params.append(entry)
        log(f"  {name:36s} theta {best.point[k]:+.3f} [{t_lo:+.3f}, {t_hi:+.3f}]   "
            f"d{poi} {r_at_lo - r_hat:+.4f} / {r_at_hi - r_hat:+.4f}")
    params.sort(key=lambda e: -e[f"impact_{poi}"])
    return {"POIs": [{"name": poi, "fit": [r_lo, r_hat, r_hi]}], "params": params, "method": "default"}
