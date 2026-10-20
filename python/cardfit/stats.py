"""Upper limits and significances, as Combine's AsymptoticLimits and Significance compute them (v10.3.1).

Asymptotic CLs limits (AsymptoticLimits.cc; Cowan, Cranmer, Gross, Vitells, arXiv:1007.1727):
  - the signal strength r is kept >= 0 (q-tilde), and the Asimov dataset is the background-only expectation after
    a background-only fit to the data, with every global observable moved to its fitted value ("a-posteriori";
    `prefit_asimov=True` gives Combine's --run blind / --noFitAsimov instead);
  - q_mu = 2 (NLL_data(r = mu, others profiled) - NLL_data(best)), and q_A the same on the Asimov dataset;
  - CLs+b = 1 - Phi(sqrt q_mu), CLb = Phi(sqrt q_A - sqrt q_mu), or for q_mu > q_A
    CLs+b = 1 - Phi((q_mu + q_A) / (2 sqrt q_A)), CLb = 1 - Phi((q_mu - q_A) / (2 sqrt q_A));
  - the observed limit is the r where CLs = CLs+b / CLb = 1 - CL;
  - expected limit at quantile p (2.5, 16, 50, 84, 97.5 %): the r where the Asimov profile likelihood reaches
    q_A(r) = (N + Phi^-1(1 - (1 - CL) p))^2, N = Phi^-1(p) (Combine's "new expected" crossing).
  Combine stops each search at 0.5 % relative accuracy on r; here every crossing is solved to 1e-6.

Significance (Significance.cc, the default profile-likelihood method): Z = sqrt(2 (NLL(r = 0) - NLL(best))), with
r >= 0 (Z = 0 for a deficit). Expected: the same on the Asimov dataset with r = 1 and every nuisance at its
nominal value (Combine's -t -1 --expectSignal 1).
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from .fit import fit

QUANTILES = {"exp-2": 0.025, "exp-1": 0.16, "exp0": 0.5, "exp+1": 0.84, "exp+2": 0.975}


def _quiet(*args):
    pass


class Profile:
    """The profile NLL of one dataset as a function of r. Each point is fitted twice, from the nearest earlier
    solution and from the global best fit, and the lower NLL is kept: the profile likelihood is the deepest
    minimum at that r, and the answer must not depend on the order in which points were visited."""

    def __init__(self, model, log=_quiet):
        self.model, self.log = model, log
        self.poi = model.poi
        self.solutions = {}                                  # r -> parameter vector
        best = fit(model, log=_quiet)                        # r free, >= 0
        alt = fit(model, start=_with(model, model.initial, model.poi, 0.0), log=_quiet)
        best = alt if alt.nll < best.nll else best           # two starts: the likelihood can have several minima
        self.best_r = best.point[model.names.index(self.poi)]
        self.min_nll = best.nll
        self.best = best
        self.solutions[self.best_r] = best.point

    def nll(self, r):
        near = min(self.solutions, key=lambda x: abs(x - r))
        res = fit(self.model, fixed={self.poi: r}, start=self.solutions[near], log=_quiet)
        if near != self.best_r:
            alt = fit(self.model, fixed={self.poi: r}, start=self.best.point, log=_quiet)
            res = alt if alt.nll < res.nll else res
        self.solutions[r] = res.point
        return res.nll

    def q(self, r):
        return max(2 * (self.nll(r) - self.min_nll), 0.0)


def _with(model, params, name, value):
    p = np.array(params, float)
    p[model.names.index(name)] = value
    return p


def asimov_background(model, prefit=False, log=_quiet):
    """Combine's Asimov dataset for limits: r = 0, the nuisances at a background-only fit to the data (or at their
    nominal values with prefit=True), global observables moved to match. Returns a model holding that dataset."""
    if prefit:
        p = _with(model, model.initial, model.poi, 0.0)
        p[: model.n_lnn] = model.gobs[: model.n_lnn]
        return model.with_data(n_obs=model.bin_yields(p))
    b = fit(model, fixed={model.poi: 0.0}, log=_quiet)
    counts, x = model.expected(b.point)
    gobs = model.gobs.copy()
    for k in model.constraint:
        gobs[k] = b.point[k]
    log(f"  Asimov dataset: background-only fit to the data (NLL {b.nll:.4f}, {b.message})")
    return model.with_data(n_obs=counts, gobs=gobs, bb_gobs=x)


def cls(profile_data, profile_asimov, r):
    """CLs, CLs+b and CLb at r (Combine's getCLs with q-tilde)."""
    qmu, qa = profile_data.q(r), profile_asimov.q(r)
    pmu = norm.sf(np.sqrt(qmu))
    one_minus_pb = norm.cdf(np.sqrt(qa) - np.sqrt(qmu))
    if qmu > qa and qa > 0:
        mos = np.sqrt(qa)
        pmu = norm.sf((qmu + qa) / (2 * mos))
        one_minus_pb = norm.sf((qmu - qa) / (2 * mos))
    return (pmu / one_minus_pb if one_minus_pb > 0 else 0.0), pmu, one_minus_pb


def _bracket(f, start, log):
    """An r above the crossing of f (f > 0 below it, < 0 above), doubling from start."""
    hi = start
    for _ in range(60):
        if f(hi) < 0:
            return hi
        hi *= 2
    raise RuntimeError("no upper limit below r = %g" % hi)


def limits(model, cl=0.95, prefit_asimov=False, observed=True, log=print):
    """Observed and expected CLs upper limits on r. Returns {"obs", "exp-2", "exp-1", "exp0", "exp+1", "exp+2"}."""
    alpha = 1 - cl
    asimov = asimov_background(model, prefit=prefit_asimov, log=log)
    pa = Profile(asimov)
    log(f"  Asimov best fit r = {pa.best_r:.4g} (should be ~0)")
    out = {}
    for key, p in QUANTILES.items():
        target = (norm.ppf(p) + norm.isf(alpha * p)) ** 2
        f = lambda r: target - pa.q(r)                                           # noqa: E731
        hi = _bracket(f, max(1e-3, out.get("exp0", 1.0)), log)
        out[key] = brentq(f, 0.0, hi, xtol=1e-9, rtol=1e-7)
    log("  expected: " + ", ".join(f"{k} {v:.5g}" for k, v in out.items()))
    if observed:
        pd = Profile(model)
        log(f"  data best fit r = {pd.best_r:.4g}")
        g = lambda r: cls(pd, pa, r)[0] - alpha                                   # noqa: E731
        lo = max(pd.best_r, 0.0) + 1e-4 * out["exp0"]
        hi = _bracket(g, max(out["exp0"], 2 * lo, 1e-3), log)
        out["obs"] = brentq(g, lo, hi, xtol=1e-9, rtol=1e-7)
        log(f"  observed: {out['obs']:.5g}")
    return out


def significance(model, expected=False, expect_signal=1.0, log=print):
    """Profile-likelihood significance of r > 0 (Z >= 0). expected=True: on the Asimov dataset with
    r = expect_signal and nominal nuisances (Combine's -t -1 --expectSignal)."""
    m = model
    if expected:
        p = _with(model, model.initial, model.poi, expect_signal)
        p[: model.n_lnn] = model.gobs[: model.n_lnn]
        m = model.with_data(n_obs=model.bin_yields(p))
    prof = Profile(m)
    null = prof.nll(0.0)
    q0 = 2 * (null - prof.min_nll)
    z = float(np.sqrt(q0)) if q0 > 0 and prof.best_r > 0 else 0.0
    log(f"  significance: best fit r = {prof.best_r:.4g}, q0 = {q0:.5g}, Z = {z:.5g}")
    return {"significance": z, "q0": q0, "best_r": prof.best_r}
