"""Independent numpy split-Rhat / ESS on chains saved by `combine-fit bayesian --chains-json`.
Implements (a) the classic split-Rhat (Gelman et al. BDA3 11.4, no rank normalisation) and Geyer initial-monotone ESS
on split chains -- the definition src/bayesian.rs:2637 claims; (b) rank-normalised split-Rhat and bulk-ESS
(Vehtari et al. 2021) for comparison. Also feeds synthetic chains (constant, shifted, AR(1)) into the library function
through the harness examples/front_rhat.rs output when given."""
import json, sys
import numpy as np
from scipy import stats


def split(chains):
    out = []
    for c in chains:
        h = len(c) // 2
        if h >= 2:
            out += [c[:h], c[h:2 * h]]
    return np.array(out)


def rhat_ess_classic(chains):
    x = split(chains)
    m, n = x.shape
    means = x.mean(1); vars_ = x.var(1, ddof=1)
    W = vars_.mean(); B = n * means.var(ddof=1)
    if not (W > 0):
        return float("nan"), float("nan")
    vplus = (n - 1) / n * W + B / n
    rhat = np.sqrt(vplus / W)
    # autocovariance per chain (biased, /n), averaged
    def acov(lag):
        return np.mean([np.sum((c[:n - lag] - mu) * (c[lag:] - mu)) / n for c, mu in zip(x, means)])
    rho = lambda t: 1 - (W - acov(t)) / vplus if t > 0 else 1.0
    s, prev, k = 0.0, np.inf, 0
    maxlag = min(n - 1, 500)
    while 2 * k < maxlag:
        p = rho(2 * k) + rho(2 * k + 1)
        if p <= 0:
            break
        p = min(p, prev); prev = p; s += p; k += 1
    tau = max(-1 + 2 * s, 0.5)
    return float(rhat), float(min(m * n / tau, 2 * m * n))


def rank_norm(chains):
    x = split(chains)
    r = stats.rankdata(x, method="average").reshape(x.shape)
    z = stats.norm.ppf((r - 3 / 8) / (x.size + 1 / 4))
    return z


def rhat_ess_rank(chains):
    z = rank_norm(chains)
    rh, ess = rhat_ess_classic([row for row in z.reshape(-1, z.shape[1])] if False else None) if False else (None, None)
    # classic formulas on the rank-normalised split chains (already split -> pass halves as full chains of 2*half)
    m, n = z.shape
    means = z.mean(1); W = z.var(1, ddof=1).mean(); B = n * means.var(ddof=1)
    vplus = (n - 1) / n * W + B / n
    rhat_bulk = np.sqrt(vplus / W)
    # folded
    x = split(chains); med = np.median(x); f = np.abs(x - med)
    rf = stats.rankdata(f, method="average").reshape(f.shape); zf = stats.norm.ppf((rf - 3 / 8) / (f.size + 1 / 4))
    Wf = zf.var(1, ddof=1).mean(); Bf = n * zf.mean(1).var(ddof=1); rhat_fold = np.sqrt(((n - 1) / n * Wf + Bf / n) / Wf)
    _, ess_bulk = rhat_ess_classic([np.concatenate([a, b]) for a, b in zip(z[0::2], z[1::2])])
    return float(max(rhat_bulk, rhat_fold)), ess_bulk


if __name__ == "__main__":
    for path in sys.argv[1:]:
        j = json.load(open(path))
        ch = j["chains"]
        # find POI chain arrays
        if isinstance(ch, dict):
            arr = ch.get(j["poi"]) or list(ch.values())[0]
        else:
            arr = [c["poi_trace"] if isinstance(c, dict) else c for c in ch]
        arr = [np.asarray(a, float) for a in arr]
        rc, ec = rhat_ess_classic(arr)
        rr, er = rhat_ess_rank(arr)
        print(f"{path}: chains={len(arr)}x{len(arr[0])} | library rhat={j['split_rhat']:.5f} ess={j['ess']:.1f} acc={j['acceptance_rate']:.3f} | numpy classic rhat={rc:.5f} ess={ec:.1f} | rank-normalised rhat={rr:.5f} bulk-ess={er:.1f} | upper={j['upper']:.4f}")
