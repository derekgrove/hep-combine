"""Plots: the 2D exclusion map and 1D limit bands, pre/post-fit stacks per region group, pulls and impacts.

The exclusion map follows the CascadesCombine macro PlotLimitJSON.C (dM vs parent mass): a 700 x 600 canvas, viridis
colour map of the 95% CL cross-section upper limit (r x sigma_theory, log scale, fb), the expected exclusion
(r = 1) in magenta with its +-1 sigma band dashed, the observed in black, a grid, "CMS Preliminary". As there,
the limit is interpolated linearly in 1/r over a Delaunay triangulation of the mass points (ROOT's TGraph2D).

Needs matplotlib (pip install 'combine-fit[plots]').
"""
import re

import numpy as np

KEYS = ("exp-2", "exp-1", "exp0", "exp+1", "exp+2", "obs")

CMS_TEXT = r"$\mathbf{CMS}$ $\mathit{Preliminary}$"

PROCESSES = {
    "TChiWZ": {
        "x": r"$m_{(\tilde{\chi}^{\pm}_{1},\,\tilde{\chi}^{0}_{2})}$ [GeV]",
        "y": r"$\Delta m(\tilde{\chi}^{\pm}_{1}, \tilde{\chi}^{0}_{1})$ [GeV]",
        "lines": [r"$pp \rightarrow \tilde{\chi}^{\pm}_{1}\,\tilde{\chi}^{0}_{2}$  (Wino)",
                  r"$\tilde{\chi}^{\pm}_{1} \rightarrow W^{*}\tilde{\chi}^{0}_{1},\ \tilde{\chi}^{0}_{2} \rightarrow Z^{*}\tilde{\chi}^{0}_{1}$"],
        "x_range": (100, 500), "y_range": (3, 150),
    },
    "TSlepSlep": {
        "x": r"$m_{\tilde{\ell}}$ [GeV]", "y": r"$m_{\tilde{\ell}} - m_{\tilde{\chi}^{0}_{1}}$ [GeV]",
        "lines": [r"$pp \rightarrow \tilde{\ell}_{L/R}\,\tilde{\ell}_{L/R};\ \tilde{\ell} \rightarrow \ell\,\tilde{\chi}^{0}_{1}$"],
        "x_range": (100, 350), "y_range": (0, 140),
    },
    "generic": {"x": r"$m_{P}$ [GeV]", "y": r"$m_{P} - m_{\tilde{\chi}^{0}_{1}}$ [GeV]", "lines": [],
                "x_range": None, "y_range": None},
}


def masses(name):
    """(parent mass, LSP mass) from a signal name: ..._SMS_<mP x 100>_<mLSP x 100> (the framework's SMS names), or a
    Combine CollectLimits key mP x 10000 + mLSP."""
    m = re.search(r"(\d+)_(\d+)$", str(name))
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return (a / 100, b / 100) if a >= 10000 else (float(a), float(b))
    k = int(float(name))
    return float(k // 10000), float(k % 10000)


def xsec_table(path, br=1.0):
    """A cross-section function of the parent mass from a CSV (mass,xsec), interpolated exponentially between
    points as XsecTool::GetXsec_SMS does, 0 outside the table."""
    rows = [l.split(",") for l in open(path) if l.strip() and not l.startswith("#") and not l.startswith("mass")]
    m = np.array([float(r[0]) for r in rows])
    x = np.array([float(r[1]) for r in rows])

    def f(mp):
        mp = np.asarray(mp, float)
        out = np.zeros_like(mp)
        inside = (mp >= m[0]) & (mp <= m[-1])
        i = np.clip(np.searchsorted(m, mp[inside]) - 1, 0, len(m) - 2)
        beta = np.log(x[i] / x[i + 1]) / (m[i + 1] - m[i])
        out[inside] = br * x[i] * np.exp(beta * (m[i] - mp[inside]))
        return out
    return f


def _style(ax):
    ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=13)


def limit_map(limits, out, xsec=None, process="TChiWZ", observed=True, lumi=None, note=None):
    """limits: {signal name or Combine mass key: {"exp0", "exp+1", "exp-1", "obs", ...}}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib.colors import LogNorm

    spec = PROCESSES.get(process, PROCESSES["generic"])
    pts = [(masses(k), v) for k, v in limits.items()]
    mp = np.array([p[0][0] for p in pts])
    dm = np.array([p[0][0] - p[0][1] for p in pts])
    if len(pts) < 3 or np.linalg.matrix_rank(np.c_[mp - mp.mean(), dm - dm.mean()]) < 2:
        raise ValueError("a 2D map needs at least three mass points that are not on one line; use limit_bands")
    tri = mtri.Triangulation(mp, dm)
    xr = spec["x_range"] or (mp.min(), mp.max())
    yr = spec["y_range"] or (dm.min(), dm.max())
    gx, gy = np.meshgrid(np.arange(xr[0], xr[1] + 1, 1.0), np.arange(yr[0], yr[1] + 1, 1.0))

    def grid(key):
        inv = np.array([1.0 / v[key] if v.get(key, 0) > 0 else np.nan for _, v in pts])
        z = mtri.LinearTriInterpolator(tri, inv)(gx, gy)
        return 1.0 / np.ma.masked_invalid(z)

    color_key = "obs" if observed and all("obs" in v for _, v in pts) else "exp0"
    r = grid(color_key)
    ul = r * (xsec(gx) if xsec else 1.0)
    ul = np.ma.masked_where(~np.isfinite(ul) | (ul <= 0), ul)

    fig = plt.figure(figsize=(7, 6), dpi=100)
    ax = fig.add_axes([0.15, 0.15, 0.65, 0.78])
    cax = fig.add_axes([0.81, 0.15, 0.03, 0.78])
    mesh = ax.pcolormesh(gx, gy, ul, cmap="viridis", norm=LogNorm(), shading="auto")
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label("95% CL upper limit [fb]" if xsec else "95% CL upper limit on r", fontsize=15)
    cb.ax.tick_params(labelsize=13)
    styles = [("exp0", "magenta", 5, "-"), ("exp+1", "#cc00cc", 4, (0, (5, 3))), ("exp-1", "#cc00cc", 4, (0, (5, 3)))]
    if observed and all("obs" in v for _, v in pts):
        styles.append(("obs", "black", 4, "-"))
    for key, color, lw, ls in styles:
        if all(key in v for _, v in pts):
            ax.contour(gx, gy, grid(key).filled(np.nan), levels=[1.0], colors=[color], linewidths=lw, linestyles=[ls])
    ax.set_xlim(*xr)
    ax.set_ylim(*yr)
    ax.grid(True, color="black", linestyle=":", linewidth=0.6, alpha=0.6)
    ax.set_xlabel(spec["x"], fontsize=17)
    ax.set_ylabel(spec["y"], fontsize=17)
    _style(ax)
    fig.text(0.16, 0.95, CMS_TEXT, fontsize=16)
    if lumi:
        fig.text(0.80, 0.95, lumi, fontsize=14, ha="right")
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=2.5, foreground="white")]
    y = 0.36
    for line in spec["lines"]:
        fig.text(0.18, y, line, fontsize=12.5, path_effects=halo)
        y -= 0.06
    lx, ly = 0.18, 0.24
    fig.add_artist(plt.Line2D([lx, lx + 0.04], [ly, ly], color="magenta", lw=2.5, transform=fig.transFigure))
    for d in (0.012, -0.012):
        fig.add_artist(plt.Line2D([lx, lx + 0.04], [ly + d, ly + d], color="#cc00cc", lw=1.5, ls=":",
                                  transform=fig.transFigure))
    fig.text(lx + 0.05, ly, r"expected $\pm$ 1 $\sigma$", fontsize=12.5, va="center", path_effects=halo)
    if any(s[0] == "obs" for s in styles):
        fig.add_artist(plt.Line2D([lx, lx + 0.04], [ly - 0.05, ly - 0.05], color="black", lw=2.5,
                                  transform=fig.transFigure))
        fig.text(lx + 0.05, ly - 0.05, "observed", fontsize=12.5, va="center", path_effects=halo)
    if spec is not PROCESSES["generic"]:
        # the region where the LSP would be massless or lighter (dM >= mP), as the macro labels it
        x0 = max(xr[0], yr[0])
        x1 = min(xr[1], yr[1])
        if x1 > x0:
            p0 = ax.transData.transform((x0, x0))
            p1 = ax.transData.transform((x1, x1))
            angle = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
            xm = x0 + 0.35 * (x1 - x0)
            ax.text(xm - 4, xm + 4, r"$m_{\tilde{\chi}^{0}_{1}} < 0$", rotation=angle, rotation_mode="anchor",
                    color="gray", fontsize=11, ha="center", va="bottom")
    if note:
        ax.text(0.98, 0.98, note, transform=ax.transAxes, fontsize=9, color="red", ha="right", va="top",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
    fig.savefig(out)
    plt.close(fig)


def limit_bands(limits, out, x="dm", xsec=None, title=None, lumi=None):
    """The classic 1D plot: expected limit with its 68% (green) and 95% (yellow) bands and the observed, against
    dM (x="dm") or the parent mass (x="mp"), in r or (with xsec) in fb."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = sorted(((masses(k), v) for k, v in limits.items()), key=lambda p: p[0][0] - p[0][1] if x == "dm" else p[0][0])
    xs = np.array([p[0][0] - p[0][1] if x == "dm" else p[0][0] for p in pts])
    scale = np.array([xsec(np.array([p[0][0]]))[0] if xsec else 1.0 for p in pts])
    col = {k: np.array([p[1].get(k, np.nan) for p in pts]) * scale for k in KEYS}
    fig, ax = plt.subplots(figsize=(7, 6), dpi=100)
    fig.subplots_adjust(left=0.15, right=0.95, bottom=0.13, top=0.92)
    ax.fill_between(xs, col["exp-2"], col["exp+2"], color="#ffcc00", label=r"expected $\pm$ 2 $\sigma$")
    ax.fill_between(xs, col["exp-1"], col["exp+1"], color="#00cc00", label=r"expected $\pm$ 1 $\sigma$")
    ax.plot(xs, col["exp0"], "k--", lw=2, label="median expected")
    if np.isfinite(col["obs"]).any():
        ax.plot(xs, col["obs"], "k-", marker="o", lw=2, label="observed")
    if not xsec:
        ax.axhline(1.0, color="red", lw=1.5)
    ax.set_yscale("log")
    ax.set_xlabel(PROCESSES["TChiWZ"]["y"] if x == "dm" else PROCESSES["TChiWZ"]["x"], fontsize=16)
    ax.set_ylabel("95% CL upper limit [fb]" if xsec else "95% CL upper limit on r", fontsize=16)
    ax.legend(frameon=False, fontsize=12, loc="upper right")
    _style(ax)
    fig.text(0.15, 0.94, CMS_TEXT, fontsize=15)
    if title:
        ax.set_title(title, fontsize=12, loc="right")
    if lumi:
        fig.text(0.95, 0.94, lumi, fontsize=13, ha="right")
    fig.savefig(out)
    plt.close(fig)


def stack(diag, out, which="fit_b", groups=None, merge=None, title=None, log=True):
    """Pre- or post-fit stack of the background processes over the bins of one group, data on top, ratio below.
    groups: [(name, [include globs], [exclude globs])]; merge: [(label, [include globs], [exclude globs])]
    (a process goes to the first merge it matches; unmatched processes are drawn as themselves). A bin or process
    matches when its whole name matches an include glob and no exclude glob. Writes <out>/<which>_<group>.pdf."""
    import fnmatch
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .diagnostics import garwood

    Path(out).mkdir(parents=True, exist_ok=True)
    groups = [g if len(g) == 3 else (g[0], g[1], []) for g in (groups or [("all", ["*"])])]
    merge = [m if len(m) == 3 else (m[0], m[1], []) for m in (merge or [])]

    def matches(name, include, exclude):
        return (any(fnmatch.fnmatchcase(name, p) for p in include)
                and not any(fnmatch.fnmatchcase(name, p) for p in exclude))
    tab = diag[which]["bins"] if which != "prefit" else diag["prefit"]["bins"]
    written = []
    for gname, include, exclude in groups:
        bins = [b for b in diag["bins"] if matches(b, include, exclude)]
        if not bins:
            continue
        stacks = {}
        for j, b in enumerate(bins):
            for proc, (val, _) in tab[b]["processes"].items():
                if "SMS" in proc or "Cascades" in proc:
                    continue
                label = next((lab for lab, inc, exc in merge if matches(proc, inc, exc)), proc)
                stacks.setdefault(label, np.zeros(len(bins)))[j] += val
        order = sorted(stacks, key=lambda k: stacks[k].sum())
        total = np.array([tab[b]["total_background"][0] for b in bins])
        err = np.array([tab[b]["total_background"][1] for b in bins])
        data = np.array([diag["data"][b] for b in bins])
        lo, hi = np.array([garwood(n) for n in data]).T
        x = np.arange(len(bins))
        fig = plt.figure(figsize=(max(8, 0.32 * len(bins) + 3), 7), dpi=100)
        ax = fig.add_axes([0.08, 0.36, 0.72, 0.56])
        rx = fig.add_axes([0.08, 0.12, 0.72, 0.22], sharex=ax)
        bottom = np.zeros(len(bins))
        cmap = plt.get_cmap("tab20")
        for i, k in enumerate(order):
            ax.bar(x, stacks[k], bottom=bottom, width=1.0, color=cmap(i % 20), label=k, linewidth=0)
            bottom += stacks[k]
        ax.bar(x, 2 * err, bottom=total - err, width=1.0, fill=False, hatch="////", linewidth=0,
               edgecolor="gray", label="uncertainty")
        ax.errorbar(x, data, yerr=[lo, hi], fmt="ko", ms=4, label="data")
        if log:
            ax.set_yscale("log")
        ax.set_ylabel("events", fontsize=14)
        ax.legend(bbox_to_anchor=(1.01, 1.0), loc="upper left", fontsize=9, frameon=False)
        ax.tick_params(labelbottom=False)
        safe = np.where(total > 0, total, np.nan)
        rx.bar(x, 2 * err / safe, bottom=1 - err / safe, width=1.0, color="lightgray", linewidth=0)
        rx.errorbar(x, data / safe, yerr=[lo / safe, hi / safe], fmt="ko", ms=4)
        rx.axhline(1.0, color="black", lw=1)
        rx.set_ylim(0, 2)
        rx.set_ylabel("data / bkg", fontsize=12)
        rx.set_xticks(x)
        rx.set_xticklabels([b.replace("Bin_", "") for b in bins], rotation=90, fontsize=6)
        rx.set_xlim(-0.5, len(bins) - 0.5)
        fig.text(0.08, 0.94, CMS_TEXT, fontsize=14)
        fig.text(0.80, 0.94, f"{gname}: {'pre-fit' if which == 'prefit' else which}", fontsize=11, ha="right")
        path = Path(out) / f"{which}_{gname}.pdf"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        written.append(str(path))
    return written


def impacts_plot(imp, out, top=30):
    """Pulls (left) and impacts on r (right) of the `top` highest-impact parameters, as plotImpacts.py lays out."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    poi = imp["POIs"][0]["name"]
    params = imp["params"][:top][::-1]
    r_lo, r_hat, r_hi = imp["POIs"][0]["fit"]
    n = len(params)
    fig, (axp, axi) = plt.subplots(1, 2, figsize=(11, 0.3 * n + 2), sharey=True, dpi=100,
                                   gridspec_kw={"width_ratios": [1, 1]})
    y = np.arange(n)
    for i, p in enumerate(params):
        lo, best, hi = p["fit"]
        pre = p["prefit"]
        width = (pre[2] - pre[0]) / 2 if p["type"] == "Gaussian" else 1.0
        centre = pre[1]
        axp.errorbar((best - centre) / width, i, xerr=[[(best - lo) / width], [(hi - best) / width]], fmt="ko", ms=4)
        d_lo, d_hi = p[poi][0] - r_hat, p[poi][2] - r_hat
        axi.barh(i, d_hi, color="#e0464b", height=0.7)
        axi.barh(i, d_lo, color="#4b7be0", height=0.7)
    axp.axvline(0, color="gray")
    for v in (-1, 1):
        axp.axvline(v, color="gray", ls=":")
    axp.set_yticks(y)
    axp.set_yticklabels([p["name"] for p in params], fontsize=8)
    axp.set_xlabel(r"$(\hat{\theta} - \theta_0) / \Delta\theta$", fontsize=13)
    axi.axvline(0, color="gray")
    axi.set_xlabel(rf"$\Delta\hat{{{poi}}}$", fontsize=13)
    fig.suptitle(rf"$\hat{{{poi}}}$ = {r_hat:.3g} $^{{+{r_hi - r_hat:.2g}}}_{{-{r_hat - r_lo:.2g}}}$", fontsize=13)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def pulls_plot(diag, out, which="fit_b"):
    """Every constrained nuisance's post-fit value and error (in units of its pre-fit width)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pars = [(n, v) for n, v in diag[which]["parameters"].items() if n != "r"]
    n = len(pars)
    fig, ax = plt.subplots(figsize=(7, 0.25 * n + 1.5), dpi=100)
    y = np.arange(n)
    ax.axvspan(-1, 1, color="#00cc00", alpha=0.3)
    ax.axvspan(-2, -1, color="#ffcc00", alpha=0.3)
    ax.axvspan(1, 2, color="#ffcc00", alpha=0.3)
    ax.errorbar([v["value"] for _, v in pars], y, xerr=[v["error"] for _, v in pars], fmt="ko", ms=4)
    ax.set_yticks(y)
    ax.set_yticklabels([p for p, _ in pars], fontsize=8)
    ax.set_xlabel(r"post-fit $\theta$ ($\pm\sigma$)", fontsize=13)
    ax.set_title(f"{which}", fontsize=11, loc="right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
