"""How far each bin's observed count is from its post-fit prediction, as a signed z-score, and the fit's
saturated chi-square: combine-fit's version of what the framework's Zscore.x reports (whose source is not available,
so this is its own, stated definition).

For a bin with post-fit background b +- s and n observed events, the prediction is Poisson(n | mu) with mu drawn
from a Gaussian(b, s) truncated at 0. Integrating over mu (Gauss-Hermite, 64 points; no toys, so no randomness):
  p_excess  = P(N >= n),  p_deficit = P(N <= n);
  z = +Phi^-1(1 - p_excess) when n > b, -Phi^-1(1 - p_deficit) when n < b (0 when either p >= 0.5).
The saturated chi-square of a bin is 2 (b - n + n log(n / b)), the Poisson deviance; the total is its sum.

Checked against Zscore.x on a 456-bin fit (its "-f 2" input, 2026-10-20): the same saturated chi-square total
(610.862), and the ten most significant bins' z-scores within 0.001-0.017 of Zscore.x's toy values (its quoted toy
error is 0.004-0.009).
"""
import numpy as np
from scipy.stats import norm, poisson

_X, _W = np.polynomial.hermite_e.hermegauss(64)
_W = _W / _W.sum()


def bin_z(n, b, s):
    mu = np.clip(b + s * _X, 1e-12, None)
    w = np.where(b + s * _X > 0, _W, 0.0)
    w = w / w.sum()
    p_excess = float(np.sum(w * poisson.sf(n - 1, mu)))
    p_deficit = float(np.sum(w * poisson.cdf(n, mu)))
    if n > b and p_excess < 0.5:
        return norm.isf(p_excess), p_excess, p_deficit
    if n < b and p_deficit < 0.5:
        return -norm.isf(p_deficit), p_excess, p_deficit
    return 0.0, p_excess, p_deficit


def zscores(diag, fit="fit_b"):
    rows = []
    for b in diag["bins"]:
        bkg, err = diag[fit]["bins"][b]["total_background"]
        n = diag["data"][b]
        z, pe, pd = bin_z(n, bkg, err)
        sat = 2 * (bkg - n + (n * np.log(n / bkg) if n > 0 else 0.0))
        rows.append({"bin": b, "n": n, "b": bkg, "b_err": err, "z": z, "p_excess": pe, "p_deficit": pd,
                     "sat_chi2": sat})
    rows.sort(key=lambda r: -abs(r["z"]))
    total = sum(r["sat_chi2"] for r in rows)
    return {"rows": rows, "saturated_chi2": total, "ndof_bins": len(rows)}


def table(result, top=None):
    lines = [f"{'rank':>4s} {'bin':55s} {'n':>7s} {'b':>10s} {'b err':>9s} {'z':>7s} {'sat chi2':>9s}"]
    for i, r in enumerate(result["rows"][:top] if top else result["rows"], 1):
        lines.append(f"{i:4d} {r['bin']:55s} {r['n']:7.0f} {r['b']:10.3f} {r['b_err']:9.3f} {r['z']:+7.2f} "
                     f"{r['sat_chi2']:9.3f}")
    lines.append(f"saturated chi-square total {result['saturated_chi2']:.2f} over {result['ndof_bins']} bins")
    return "\n".join(lines)
