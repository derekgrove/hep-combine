"""Checks on a model that predict fit trouble before any fit runs. Each finding is a readable sentence.

What each check catches, and why it matters (all seen on a real analysis card):
- large kappa: an lnN factor beyond `max_kappa` (either side). Usually a ratio of two tiny yields, e.g. a
  JES variation where one event migrates into a cell whose nominal yield nearly cancels. It lets the fit
  scale a near-empty cell up by a large factor.
- same-sided kappa: kappa_down and kappa_up on the same side of 1. The yield then rises (or falls) for both
  signs of the nuisance, which makes the likelihood non-convex in it; with several such entries the
  likelihood has several minima and a single fit can stop in the wrong one.
- MC error above yield: a cell whose MC statistical error exceeds its yield (cancelling positive and negative
  weights, or a handful of events). With autoMCStats its error scales with its normalisation, so a large
  kappa on it lets the fit buy MC uncertainty.
- empty bin with MC-stat freedom: a bin observing 0 events whose MC error could pin its expectation at 0, a
  kink where Hessian-based errors are meaningless.
"""
from collections import Counter

import numpy as np


def lint(model, max_kappa=3.0, show=5):
    findings = []
    log_k = np.maximum(np.abs(model.log_hi), np.abs(model.log_lo))
    big = log_k > np.log(max_kappa)
    if big.any():
        per = Counter({model.lnn_names[k]: int(big[:, k].sum()) for k in np.where(big.any(0))[0]})
        i, k = np.unravel_index(np.argmax(np.where(big, log_k, 0)), big.shape)
        findings.append(
            f"{int(big.sum())} lnN entries beyond x{max_kappa:g}: " + ", ".join(f"{n} {c}" for n, c in per.most_common(show))
            + f". Largest: {model.lnn_names[k]} on {model.cells[i]}, kappa down/up "
              f"{np.exp(-model.log_lo[i, k]):.3g}/{np.exp(model.log_hi[i, k]):.3g}, cell yield {model.rate[i]:.3g}")
    present = (model.log_hi != 0) | (model.log_lo != 0)
    same = present & (np.sign(model.log_hi) == -np.sign(model.log_lo)) & (model.log_hi != 0) & (model.log_lo != 0)
    if same.any():
        per = Counter({model.lnn_names[k]: int(same[:, k].sum()) for k in np.where(same.any(0))[0]})
        findings.append(f"{int(same.sum())} same-sided lnN entries (both kappas on one side of 1), which make the "
                        f"likelihood non-convex: " + ", ".join(f"{n} {c}" for n, c in per.most_common(show)))
    if model.bb.any() or model.rel_err.any():
        over = np.where(model.rel_err > 1)[0]
        if len(over):
            per = Counter(model.cells[i][1] for i in over)
            findings.append(f"{len(over)} cells with MC error above their yield: "
                            + ", ".join(f"{p} {c}" for p, c in per.most_common(show)))
        nu = model.cell_yields(model.initial)
        empty = np.where(model.bb & (model.n_obs == 0))[0]
        for j in empty:
            cells = np.where(model.cell_bin == j)[0]
            grow = np.exp(log_k[cells].sum(1))                  # yield reachable at |theta| = 1 on every lnN
            T_max = np.sqrt(((model.rel_err[cells] * nu[cells] * grow) ** 2).sum())
            findings.append(f"bin {model.bins[j]} observes 0; its MC error can reach {T_max:.3g} against a "
                            f"pre-fit yield of {nu[cells].sum():.3g}: the fit may pin its expectation at 0")
    return findings
