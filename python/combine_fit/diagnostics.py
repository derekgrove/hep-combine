"""What Combine's FitDiagnostics produces, from the card alone: the background-only and signal-plus-background fits,
every nuisance's pull, and the pre-fit and post-fit yield of every process in every bin with its uncertainty.

Uncertainties on yields, two ways:
  - linear (default): J C J^T, with J the derivative of each yield with respect to the parameters and C their
    covariance (post-fit: the fit's; pre-fit: each constraint's width). Exact for small changes, deterministic.
  - toys=N: Combine's way (FitDiagnostics --saveWithUncertainties, 200 toys by default): draw N parameter sets from
    a Gaussian with that covariance, and take the RMS of each yield around its central value. With extreme lnN
    factors this can be far larger than the linear value (one draw at theta = 3 of a x2920 factor dominates).
Bin totals also carry the MC-statistical uncertainty when the card has autoMCStats (T_b times the width of the bin's
Barlow-Beeston parameter: 1 pre-fit, 1 / sqrt(1 + n T^2 / mu^2) post-fit).

Data uncertainty in the CSV follows CreatePrePostCSV.C: TGraphAsymmErrors::GetErrorY of Combine's data graph, i.e.
sqrt((lo^2 + hi^2) / 2) of the 68% Garwood (Poisson) interval.
"""
import numpy as np
from scipy.stats import chi2

from .fit import fit
from .model import h, dh


def _quiet(*args):
    pass


def jacobian(model, params):
    """d(yield of cell c) / d(parameter k), cells x parameters."""
    nu = model.cell_yields(params)
    t = params[: model.n_lnn]
    small = np.abs(t) < 0.5
    da = small.astype(float)
    db = np.where(small, h(2 * t) + 2 * t * dh(2 * t), 0.0)
    dc = (~small & (t >= 0)).astype(float)
    dd = (~small & (t < 0)).astype(float)
    J = np.zeros((len(model.cells), len(model.names)))
    J[:, : model.n_lnn] = nu[:, None] * (model.avg * da + model.halfdiff * db + model.log_hi * dc + model.log_lo * dd)
    if model.n_rp:
        rp = params[model.n_lnn: model.n_lnn + model.n_rp]
        factors = np.where(model.rp_matrix > 0, rp[None, :], 1.0)
        unscaled = model.cell_yields(np.r_[params[: model.n_lnn], np.ones(model.n_rp), params[-1]])
        for j in range(model.n_rp):             # the cell's other rateParams: right also when rp_j = 0
            J[:, model.n_lnn + j] = model.rp_matrix[:, j] * unscaled * np.prod(np.delete(factors, j, axis=1), axis=1)
    r = params[-1]
    base = model.with_data().cell_yields(np.r_[params[:-1], 1.0])
    J[:, -1] = np.where(model.is_signal, base, 0.0)
    return J


def garwood(n):
    """68% Poisson interval of a count: (lower error, upper error)."""
    lo = n - (chi2.ppf(0.158655, 2 * n) / 2 if n > 0 else 0.0)
    hi = chi2.ppf(0.841345, 2 * n + 2) / 2 - n
    return lo, hi


def yields(model, params, cov, toys=0, seed=1, prefit=False):
    """Per cell and per bin (background, signal, total) yields with uncertainties at params, from cov (full
    parameter covariance, zero rows for fixed parameters)."""
    nu = model.cell_yields(params)
    J = jacobian(model, params)
    nb = len(model.bins)
    sig = model.is_signal
    agg = {}
    for name, mask in (("background", ~sig), ("signal", sig), ("total", np.ones_like(sig))):
        A = np.zeros((nb, len(model.cells)))
        A[model.cell_bin[mask], np.where(mask)[0]] = 1.0
        agg[name] = A
    nu_b = np.bincount(model.cell_bin, weights=nu, minlength=nb)
    x, T = model.bb_profile(nu, nu_b) if not prefit else (np.zeros(nb), _T(model, nu))
    shift = T * x
    if prefit:
        s_x = np.where(model.bb, 1.0, 0.0)
    else:
        mu = np.maximum(nu_b + shift, 1e-12)
        s_x = np.where(model.bb, 1.0 / np.sqrt(1.0 + model.n_obs * T ** 2 / mu ** 2), 0.0)
    out = {"cell": (nu, None), "bins": {}}
    if toys:
        rng = np.random.default_rng(seed)
        free = np.diag(cov) > 0
        L = np.linalg.cholesky(cov[np.ix_(free, free)] + 1e-12 * np.eye(free.sum()))
        lo = np.array([b[0] if b[0] is not None else -np.inf for b in model.bounds])
        hi = np.array([b[1] if b[1] is not None else np.inf for b in model.bounds])
        dev_cell = np.zeros(len(nu))
        dev = {k: np.zeros(nb) for k in agg}
        for _ in range(toys):
            p = params.copy()
            p[free] = np.clip(params[free] + L @ rng.standard_normal(free.sum()), lo[free], hi[free])
            nt = model.cell_yields(p)
            dx = rng.standard_normal(nb) * s_x
            dev_cell += (nt - nu) ** 2
            for k, A in agg.items():
                extra = T * dx if k != "signal" else 0.0
                dev[k] += (A @ nt + extra - A @ nu) ** 2
        cell_err = np.sqrt(dev_cell / toys)
        bin_err = {k: np.sqrt(v / toys) for k, v in dev.items()}
    else:
        cell_err = np.sqrt(np.einsum("ck,kl,cl->c", J, cov, J))
        bin_err = {}
        for k, A in agg.items():
            JB = A @ J
            var = np.einsum("bk,kl,bl->b", JB, cov, JB)
            if k != "signal":
                var = var + (T * s_x) ** 2
            bin_err[k] = np.sqrt(var)
    out["cell"] = (nu, cell_err)
    for k, A in agg.items():
        val = A @ nu + (shift if k != "signal" else 0.0)
        out["bins"][k] = (val, bin_err[k])
    return out


def _T(model, nu):
    return np.where(model.bb, np.sqrt(np.bincount(model.cell_bin, weights=(model.rel_err * nu) ** 2,
                                                  minlength=len(model.bins))), 0.0)


def _full_cov(model, res):
    C = np.zeros((len(model.names), len(model.names)))
    idx = [model.names.index(n) for n in res.names]
    C[np.ix_(idx, idx)] = res.covariance
    return C


def _table(model, ys, signal_scale=1.0):
    nu, err = ys["cell"]
    bins = {}
    for j, b in enumerate(model.bins):
        cells = np.where(model.cell_bin == j)[0]
        bins[b] = {
            "processes": {model.cells[i][1]: [float(nu[i]), float(err[i])] for i in cells},
            "total_background": [float(ys["bins"]["background"][0][j]), float(ys["bins"]["background"][1][j])],
            "total_signal": [float(ys["bins"]["signal"][0][j]), float(ys["bins"]["signal"][1][j])],
            "total": [float(ys["bins"]["total"][0][j]), float(ys["bins"]["total"][1][j])],
        }
    return bins


def fit_diagnostics(model, toys=0, seed=1, skip_sb=False, log=print):
    """Pre-fit, background-only and signal-plus-background results, as one dict (written as JSON by the CLI)."""
    poi = model.poi
    prefit_params = model.initial.copy()
    prefit_params[: model.n_lnn] = model.gobs[: model.n_lnn]
    prior = np.zeros((len(model.names), len(model.names)))
    for k, (_, sd, su) in model.constraint.items():
        prior[k, k] = (0.5 * (sd + su)) ** 2
    out = {"bins": model.bins, "data": {b: float(n) for b, n in zip(model.bins, model.n_obs)}}
    out["prefit"] = {"bins": _table(model, yields(model, prefit_params, prior, toys, seed, prefit=True))}
    log("background-only fit (r = 0):")
    fb = fit(model, fixed={poi: 0.0}, log=log)
    out["fit_b"] = _fit_entry(model, fb, toys, seed)
    if not skip_sb:
        log("signal-plus-background fit (r free, >= 0):")
        fs = fit(model, log=log)
        alt = fit(model, start=fb.point, log=_quiet)
        fs = alt if alt.nll < fs.nll else fs
        out["fit_s"] = _fit_entry(model, fs, toys, seed)
    return out


def _fit_entry(model, res, toys, seed):
    cov = _full_cov(model, res)
    return {
        "nll": res.nll, "edm": res.edm, "converged": res.converged, "message": res.message,
        "warnings": res.warnings,
        "parameters": {n: {"value": float(v), "error": float(e)} for n, v, e in zip(res.names, res.values, res.errors)},
        "fixed": {n: float(res.point[i]) for i, n in enumerate(model.names) if n not in res.names},
        "bins": _table(model, yields(model, res.point, cov, toys, seed)),
        "correlation": _correlation(res),
    }


def _correlation(res):
    d = np.sqrt(np.clip(np.diag(res.covariance), 1e-300, None))
    return {"names": res.names, "matrix": (res.covariance / np.outer(d, d)).round(6).tolist()}


def prepost_csv(diag, path, fit="fit_b"):
    """CreatePrePostCSV.C's two files: <path> and <path stem>_zscore.txt."""
    rows = ["RegionName BinNumber bprefit bprefit_err bpostfit bpostfit_err data data_err"]
    z = []
    for i, b in enumerate(diag["bins"], 1):
        pre = diag["prefit"]["bins"][b]["total_background"]
        post = diag[fit]["bins"][b]["total_background"]
        n = diag["data"][b]
        lo, hi = garwood(n)
        rows.append(f"{b} 1 {pre[0]:g} {pre[1]:g} {post[0]:g} {post[1]:g} {n:g} {np.sqrt(0.5 * (lo * lo + hi * hi)):g}")
        z.append(f"{i} {b} {post[0]:g} {post[1]:g} {n:g}")
    with open(path, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    zpath = str(path)[: -len(".csv")] + "_zscore.txt" if str(path).endswith(".csv") else str(path) + "_zscore.txt"
    with open(zpath, "w") as fh:
        fh.write("\n".join(z) + "\n")
    return zpath
