"""The likelihood of a counting datacard, as Combine builds it, with an analytic gradient.

    nu_c(theta)   = rate_c * exp( sum_k f(theta_k; kappa_ck) ) * prod(rateParams on c) * (r if c is signal)
    nu_b          = sum of nu_c over the cells c of bin b
    NLL(theta)    = sum_b [ nu_b - n_b log nu_b ]  +  sum_k theta_k^2 / 2  +  param constraints

f is Combine's asymmetric log-normal (CombineMathFuncs.h logKappaForX, v10.3.1):
    |theta| >= 0.5:  f = theta * (log kappa_up if theta >= 0 else -log kappa_down)
    |theta| <  0.5:  f = theta * (avg + halfdiff * h(2 theta)),  h(x) = (3x^5 - 10x^3 + 15x) / 8
    with avg, halfdiff the mean and half-difference of log kappa_up and -log kappa_down.
A symmetric kappa is (1/kappa, kappa), for which f = theta * log kappa everywhere.

Parameters are one vector: [lnN nuisances..., rateParams..., r]. Constants (n_b log n_b terms) are left out, so
NLL values differ from Combine's by a constant; differences and minima do not.

autoMCStats, "Barlow-Beeston lite" (CMSHistErrorPropagator.cc, v10.3.1): a bin b gets one parameter x_b,
    nu_b = sum_c nu_c + T_b x_b,   T_b = sqrt( sum_c (rel_c nu_c)^2 ),   constraint x_b^2 / 2,
where rel_c is the relative MC error of cell c (histogram error / content), so each process's MC error scales
with its current normalisation. x_b is profiled in closed form (Combine's analytic Barlow-Beeston): it solves
    x^2 + x (T + V/T) + (V - n) = 0   (the larger root),   V = sum_c nu_c.
Which bins get one: Combine decides at setup, from the pre-fit yields with signal left out unless
include-signal: no parameter if the error is 0; per-process parameters if round(sum^2 / err^2) <= threshold
(not supported here yet: an error names the bins); otherwise x_b.
"""
import copy
import fnmatch

import numpy as np


def h(x):
    return 0.125 * x * (x * x * (3 * x * x - 10) + 15)


def dh(x):
    return 0.125 * (15 * x ** 4 - 30 * x * x + 15)


class Model:
    def __init__(self, card, poi="r", mc_errors=None):
        """mc_errors: {(bin, process): (content, error)} from the shapes files; needed for autoMCStats."""
        self.card = card
        self.bins = list(card.bins)
        bin_index = {b: i for i, b in enumerate(self.bins)}
        self.cells = list(card.cells)
        self.cell_bin = np.array([bin_index[b] for b, _ in self.cells])
        self.rate = np.array([card.rates[c] for c in self.cells], float)
        self.is_signal = np.array([p in card.signals for _, p in self.cells])
        self.n_obs = np.array([card.observation[b] for b in self.bins], float)

        # lnN effects as dense (cells x nuisances) matrices of log kappa_up and -log kappa_down
        self.lnn_names = [l.name for l in card.lognormals]
        cell_index = {c: i for i, c in enumerate(self.cells)}
        n_c, n_k = len(self.cells), len(self.lnn_names)
        self.log_hi = np.zeros((n_c, n_k))
        self.log_lo = np.zeros((n_c, n_k))
        for k, ln in enumerate(card.lognormals):
            for cell, (k_down, k_up) in ln.effects.items():
                self.log_hi[cell_index[cell], k] = np.log(k_up)
                self.log_lo[cell_index[cell], k] = -np.log(k_down)
        self.avg = 0.5 * (self.log_hi + self.log_lo)
        self.halfdiff = 0.5 * (self.log_hi - self.log_lo)

        # rateParams: a 0/1 matrix (cells x rateParams)
        self.rp_names = [rp.name for rp in card.rate_params]
        self.rp_matrix = np.zeros((n_c, len(self.rp_names)))
        for j, rp in enumerate(card.rate_params):
            for bpat, ppat in rp.targets:
                for i, (b, p) in enumerate(self.cells):
                    if fnmatch.fnmatchcase(b, bpat) and fnmatch.fnmatchcase(p, ppat):
                        self.rp_matrix[i, j] = 1

        self.poi = poi
        self.names = self.lnn_names + self.rp_names + [poi]
        self.n_lnn, self.n_rp = n_k, len(self.rp_names)
        self.initial = np.array([0.0] * n_k + [rp.initial for rp in card.rate_params] + [1.0])
        # r >= 0, as in Combine (its default range is [0, 20], widened when a limit needs it)
        self.bounds = ([(None, None)] * n_k
                       + [rp.bounds or (None, None) for rp in card.rate_params] + [(0.0, None)])
        # Gaussian constraints: every lnN nuisance (0, 1), plus param lines (on any parameter)
        self.constraint = {k: (0.0, 1.0, 1.0) for k in range(n_k)}
        for p in card.params:
            if p.name not in self.names:
                raise ValueError(f"param {p.name}: no such parameter in the model")
            self.constraint[self.names.index(p.name)] = (p.mean, p.sigma_down, p.sigma_up)
        # global observables: the centre of each constraint (Combine's "global observables"). They are the
        # nominal means for real data; an Asimov dataset made after a fit moves them to the fitted values.
        self.gobs = np.zeros(len(self.names))
        for k, (mean, _, _) in self.constraint.items():
            self.gobs[k] = mean
        self._setup_mc_stats(card, mc_errors)
        self.bb_gobs = np.zeros(len(self.bins))                  # global observables of the MC-stat parameters

    def with_data(self, n_obs=None, gobs=None, bb_gobs=None):
        """The same model with other observed counts and/or global observables (e.g. an Asimov dataset)."""
        m = copy.copy(self)
        if n_obs is not None:
            m.n_obs = np.asarray(n_obs, float)
        if gobs is not None:
            m.gobs = np.asarray(gobs, float)
        if bb_gobs is not None:
            m.bb_gobs = np.asarray(bb_gobs, float)
        return m

    def expected(self, params):
        """Expected count per bin at params, with each MC-stat parameter at its best value for the current data,
        and those values: (counts, x)."""
        nu_c = self.cell_yields(params)
        nu_b = np.bincount(self.cell_bin, weights=nu_c, minlength=len(self.bins))
        x, T = self.bb_profile(nu_c, nu_b)
        return np.maximum(nu_b + T * x, 0.0), x

    def _setup_mc_stats(self, card, mc_errors):
        self.bb = np.zeros(len(self.bins), bool)                 # bins with a Barlow-Beeston-lite parameter
        self.rel_err = np.zeros(len(self.cells))
        if not card.auto_mc_stats:
            return
        if mc_errors is None:
            raise ValueError("the card has autoMCStats: pass mc_errors (hep_combine_ref.shapes.read_cells)")
        flags = {}
        for a in card.auto_mc_stats:
            for b in self.bins:
                if fnmatch.fnmatchcase(b, a.channel):
                    flags[b] = a
        for i, c in enumerate(self.cells):
            content, error = mc_errors.get(c, (0.0, 0.0))
            self.rel_err[i] = error / content if content > 0 else 0.0
        nu = self.cell_yields(self.initial)                      # pre-fit, r = 1, as at text2workspace time
        err = self.rel_err * nu
        per_process = []
        for j, b in enumerate(self.bins):
            a = flags.get(b)
            if a is None:
                continue
            use = (self.cell_bin == j) & (a.include_signal | ~self.is_signal)
            sub_sum, sub_err = nu[use].sum(), np.sqrt((err[use] ** 2).sum())
            if sub_err <= 0:
                continue
            if np.floor(0.5 + sub_sum ** 2 / sub_err ** 2) <= a.threshold:
                per_process.append(b)
                continue
            self.bb[j] = True
        if per_process:
            raise NotImplementedError(f"{len(per_process)} bins are below the autoMCStats threshold and need "
                                      f"per-process parameters (not supported yet), e.g. {per_process[:3]}")

    # ---- expected yields ----
    def _log_factor(self, theta):
        """sum_k f(theta_k) for every cell, and its derivative matrix pieces."""
        t = theta[: self.n_lnn]
        small = np.abs(t) < 0.5
        a = np.where(small, t, 0.0)                         # coefficient of avg
        b = np.where(small, t * h(2 * t), 0.0)              # coefficient of halfdiff
        c = np.where(~small & (t >= 0), t, 0.0)             # coefficient of log_hi
        d = np.where(~small & (t < 0), t, 0.0)              # coefficient of log_lo
        F = self.avg @ a + self.halfdiff @ b + self.log_hi @ c + self.log_lo @ d
        # derivatives of each coefficient with respect to theta_k
        da = small.astype(float)
        db = np.where(small, h(2 * t) + 2 * t * dh(2 * t), 0.0)
        dc = (~small & (t >= 0)).astype(float)
        dd = (~small & (t < 0)).astype(float)
        return F, (da, db, dc, dd)

    def cell_yields(self, params):
        F, _ = self._log_factor(params)
        nu = self.rate * np.exp(F)
        rp = params[self.n_lnn: self.n_lnn + self.n_rp]
        if self.n_rp:
            nu = nu * np.prod(np.where(self.rp_matrix > 0, rp[None, :], 1.0), axis=1)
        return np.where(self.is_signal, nu * params[-1], nu)

    def bin_yields(self, params, signal=True):
        nu = self.cell_yields(params)
        if not signal:
            nu = np.where(self.is_signal, 0.0, nu)
        return np.bincount(self.cell_bin, weights=nu, minlength=len(self.bins))

    def bb_profile(self, nu_c, nu_b):
        """Best x_b for each Barlow-Beeston-lite bin (0 elsewhere), and T_b."""
        T = np.sqrt(np.bincount(self.cell_bin, weights=(self.rel_err * nu_c) ** 2, minlength=len(self.bins)))
        T = np.where(self.bb, T, 0.0)
        x = np.zeros(len(self.bins))
        on = self.bb & (T > 0)
        if on.any():
            V, Tn, n, g = nu_b[on], T[on], self.n_obs[on], self.bb_gobs[on]
            b = Tn + V / Tn - g
            c = V - n - (V / Tn) * g
            tmp = -0.5 * (b + np.copysign(1.0, b) * np.sqrt(b * b - 4 * c))
            x[on] = np.maximum(tmp, c / tmp)
        return x, T

    def warnings(self, params):
        """Conditions at a point that make Hessian-based errors unreliable, as readable sentences."""
        out = []
        nu_c = self.cell_yields(params)
        nu_b = np.bincount(self.cell_bin, weights=nu_c, minlength=len(self.bins))
        x, T = self.bb_profile(nu_c, nu_b)
        at_zero = np.where(self.bb & (self.n_obs == 0) & (T * T >= nu_b))[0]
        for j in at_zero:
            out.append(f"bin {self.bins[j]} observes 0 and its MC error ({T[j]:.3g}) exceeds sqrt(yield) "
                       f"({nu_b[j]:.3g}): its expectation is pinned at 0, a kink in the likelihood")
        return out

    # ---- NLL and gradient ----
    def nll(self, params):
        return self.nll_and_grad(params)[0]

    def nll_and_grad(self, params):
        F, (da, db, dc, dd) = self._log_factor(params)
        base = self.rate * np.exp(F)
        rp = params[self.n_lnn: self.n_lnn + self.n_rp]
        rp_factor = np.prod(np.where(self.rp_matrix > 0, rp[None, :], 1.0), axis=1) if self.n_rp else 1.0
        r = params[-1]
        nu_c = base * rp_factor * np.where(self.is_signal, r, 1.0)
        nu_b = np.bincount(self.cell_bin, weights=nu_c, minlength=len(self.bins))
        x, T = self.bb_profile(nu_c, nu_b)
        mu_b = nu_b + T * x                                         # expected count with the MC-stat shift
        empty = self.n_obs == 0
        # a bin observing 0 may reach expectation 0 (the MC-stat parameter's boundary): its term is mu, no log
        mu_b = np.where(empty, np.maximum(mu_b, 0.0), mu_b)
        if np.any(mu_b[~empty] <= 0):
            return np.inf, np.zeros_like(params)
        log_term = np.where(empty, 0.0, self.n_obs * np.log(np.where(empty, 1.0, mu_b)))
        nll = np.sum(mu_b - log_term) + 0.5 * np.sum(np.where(self.bb, (x - self.bb_gobs) ** 2, 0.0))
        mu_b = np.where(empty, 1.0, mu_b)                           # only n/mu is used below; n = 0 there
        # dNLL/dnu_c: through V_b, and through T_b (x_b is at its optimum, so it does not contribute)
        safe_T = np.where(T > 0, T, 1.0)
        dT = np.where(self.bb[self.cell_bin], self.rel_err ** 2 * nu_c / safe_T[self.cell_bin], 0.0)
        g_nu = (1 - self.n_obs / mu_b)[self.cell_bin] * (1 + x[self.cell_bin] * dT)
        w = g_nu * nu_c                                             # dNLL/dlog(nu_c)
        grad = np.zeros_like(params)
        grad[: self.n_lnn] = (self.avg.T @ w) * da + (self.halfdiff.T @ w) * db + (self.log_hi.T @ w) * dc \
            + (self.log_lo.T @ w) * dd
        sig = np.where(self.is_signal, r, 1.0)
        if self.n_rp:
            # d nu_c / d rp_j = (nu_c without rp_j): the product of the cell's other rateParams, so it stays right
            # when rp_j = 0 (a normalisation on its lower bound)
            factors = np.where(self.rp_matrix > 0, rp[None, :], 1.0)
            for j in range(self.n_rp):
                others = np.prod(np.delete(factors, j, axis=1), axis=1)
                grad[self.n_lnn + j] = np.sum(g_nu * base * sig * others * self.rp_matrix[:, j])
        grad[-1] = np.sum((g_nu * base * rp_factor)[self.is_signal])
        for k, (_, s_down, s_up) in self.constraint.items():
            x = params[k] - self.gobs[k]
            s = s_up if x >= 0 else s_down
            nll += 0.5 * (x / s) ** 2
            grad[k] += x / s ** 2
        return nll, grad
