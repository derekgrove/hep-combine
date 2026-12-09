"""hep-combine-ref command line (`python -m hep_combine_ref`).

    python -m hep_combine_ref summary      <card>
    python -m hep_combine_ref lint         <card> [--max-kappa 3]
    python -m hep_combine_ref fit          <card> [--fix r=0] [--starts N] [--json out.json]
    python -m hep_combine_ref limits       <card> [<card> ...] [--json limits.json] [--blind] [--cl 0.95]
    python -m hep_combine_ref significance <card> [<card> ...] [--expected [--expect-signal 1]] [--json out.json]
    python -m hep_combine_ref diagnostics  <card> --out DIR [--toys 200] [--groups groups.toml] [--no-plots]
    python -m hep_combine_ref impacts      <card> --out DIR [--r-min 0] [--top 30]
    python -m hep_combine_ref plot-limits  <limits.json> --out FILE [--xsec xsec.csv] [--process TChiWZ] [--bands] [--expected-only]

`fit` prints every step (minimiser, Newton refinement, Hessian), the parameters, the least-constrained
directions, and any warnings. With --starts N it also fits from N random starting points and lists every
distinct minimum, best first: more than one means a single fit can stop in the wrong place.

`limits` and `significance` follow Combine's AsymptoticLimits and Significance; `diagnostics` its FitDiagnostics
(+ a pre/post-fit CSV, z-scores, pulls and stack plots); `impacts` combineTool's Impacts.
Every JSON written is keyed by the card's signal process (several cards make one file, as CollectLimits does).
"""
import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

import numpy as np

from . import load, read, fit, find_minima
from .lint import lint


def _plain(o):
    """JSON for numpy values."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"cannot write {type(o).__name__} as JSON")


def _signal_key(model, path):
    """The signal process's name when it carries its masses (..._<m1>_<m2>), else the card's file name."""
    sig = sorted({p for _, p in model.cells if p in model.card.signals})
    return sig[0] if len(sig) == 1 and re.search(r"\d+_\d+$", sig[0]) else Path(path).stem


def _groups(path, bins):
    if path:
        cfg = tomllib.load(open(path, "rb"))
        groups = [(g["name"], g.get("include", g.get("bins", [])), g.get("exclude", [])) for g in cfg.get("group", [])]
        merge = [(m.get("name", m.get("label")), m.get("include", m.get("processes", [])), m.get("exclude", []))
                 for m in cfg.get("merge", [])]
        return groups, merge
    if len(bins) <= 60:
        return [("all", ["*"], [])], []
    keys = []
    for b in bins:                      # default: one plot per region, the first four name tokens after "Bin_"
        k = "_".join(b.replace("Bin_", "").split("_")[:4])
        if k not in keys:
            keys.append(k)
    return [(k, [f"Bin_{k}_*", f"Bin_{k}"], []) for k in keys], []


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m hep_combine_ref", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("summary", "lint", "fit", "limits", "significance", "diagnostics", "impacts"):
        p = sub.add_parser(name)
        p.add_argument("card", nargs="+" if name in ("limits", "significance") else None)
        p.add_argument("--mass", default="120", help="value of $MASS in shapes lines (default 120)")
        if name == "lint":
            p.add_argument("--max-kappa", type=float, default=3.0)
        if name == "fit":
            p.add_argument("--fix", action="append", default=[], help="name=value, e.g. r=0 for a background-only fit")
            p.add_argument("--starts", type=int, default=0, help="also fit from N random starting points")
            p.add_argument("--json", help="write the result here")
        if name == "limits":
            p.add_argument("--cl", type=float, default=0.95)
            p.add_argument("--blind", action="store_true", help="expected only, from the pre-fit Asimov (Combine's --run blind)")
            p.add_argument("--json", help="write {signal: {exp-2 .. exp+2, obs}} here")
        if name == "significance":
            p.add_argument("--expected", action="store_true", help="on the Asimov dataset (Combine's -t -1)")
            p.add_argument("--expect-signal", type=float, default=1.0)
            p.add_argument("--json")
        if name in ("diagnostics", "impacts"):
            p.add_argument("--out", required=True, help="output directory")
        if name == "diagnostics":
            p.add_argument("--toys", type=int, default=0, help="yield uncertainties from N parameter draws (Combine uses 200)")
            p.add_argument("--groups", help="TOML: [[group]] name, include, exclude (bin globs); [[merge]] name, include, exclude (process globs)")
            p.add_argument("--skip-sb", action="store_true", help="background-only fit only")
            p.add_argument("--no-plots", action="store_true")
        if name == "impacts":
            p.add_argument("--r-min", type=float, default=0.0)
            p.add_argument("--expected", action="store_true", help="on the Asimov dataset with r = --expect-signal")
            p.add_argument("--expect-signal", type=float, default=1.0)
            p.add_argument("--top", type=int, default=30)
    p = sub.add_parser("plot-limits")
    p.add_argument("json")
    p.add_argument("--out", required=True)
    p.add_argument("--xsec", help="CSV of mass,xsec [fb] for the parent (exponential interpolation, as XsecTool)")
    p.add_argument("--br", type=float, default=1.0, help="branching fraction applied to the cross-section")
    p.add_argument("--process", default="TChiWZ", help="axis labels and ranges: TChiWZ, TSlepSlep, generic")
    p.add_argument("--bands", action="store_true", help="1D plot of the bands against dM instead of the 2D map")
    p.add_argument("--expected-only", action="store_true")
    p.add_argument("--lumi", help='e.g. "138 fb$^{-1}$ (13 TeV)"')
    p.add_argument("--note", help="small red note under the title (e.g. 'demonstration')")
    args = ap.parse_args(argv)

    if args.command == "summary":
        print(read(args.card).summary())
        return 0
    if args.command == "plot-limits":
        from . import plots
        limits = json.load(open(args.json))
        xs = plots.xsec_table(args.xsec, args.br) if args.xsec else None
        if args.bands:
            plots.limit_bands(limits, args.out, xsec=xs, lumi=args.lumi)
        else:
            plots.limit_map(limits, args.out, xsec=xs, process=args.process, observed=not args.expected_only,
                            lumi=args.lumi, note=args.note)
        print(f"wrote {args.out}")
        return 0

    if args.command in ("limits", "significance"):
        from .stats import limits, significance
        results = {}
        for path in args.card:
            model = load(path, mass=args.mass)
            key = _signal_key(model, path)
            print(f"{key} ({path})")
            if args.command == "limits":
                results[key] = limits(model, cl=args.cl, prefit_asimov=args.blind, observed=not args.blind)
            else:
                results[key] = significance(model, expected=args.expected, expect_signal=args.expect_signal)
        if args.json:
            json.dump(results, open(args.json, "w"), indent=1, default=_plain)
            print(f"wrote {args.json}")
        return 0

    model = load(args.card, mass=args.mass)
    if args.command == "lint":
        findings = lint(model, max_kappa=args.max_kappa)
        print(read(args.card).summary())
        print("\n".join(f"- {f}" for f in findings) if findings else "no findings")
        return 1 if findings else 0

    if args.command == "diagnostics":
        from .diagnostics import fit_diagnostics, prepost_csv
        from .zscore import zscores, table
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        diag = fit_diagnostics(model, toys=args.toys, skip_sb=args.skip_sb)
        json.dump(diag, open(out / "diagnostics.json", "w"), indent=1, default=_plain)
        zpath = prepost_csv(diag, out / "fitDiagnosticsCSV.csv")
        z = zscores(diag)
        (out / "zscores.txt").write_text(table(z) + "\n")
        print(table(z, top=15))
        written = [out / "diagnostics.json", out / "fitDiagnosticsCSV.csv", zpath, out / "zscores.txt"]
        if not args.no_plots:
            from . import plots
            groups, merge = _groups(args.groups, diag["bins"])
            for which in ("prefit", "fit_b"):
                written += plots.stack(diag, out / "stacks", which=which, groups=groups, merge=merge)
            plots.pulls_plot(diag, out / "pulls_fit_b.pdf")
            written.append(out / "pulls_fit_b.pdf")
        print("wrote:\n  " + "\n  ".join(str(w) for w in written))
        return 0

    if args.command == "impacts":
        from .impacts import impacts
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        imp = impacts(model, r_min=args.r_min, expect_signal=args.expect_signal if args.expected else None)
        json.dump(imp, open(out / "impacts.json", "w"), indent=1, default=_plain)
        from . import plots
        plots.impacts_plot(imp, out / "impacts.pdf", top=args.top)
        print(f"wrote {out / 'impacts.json'} and {out / 'impacts.pdf'}")
        return 0

    fixed = {}
    for item in args.fix:
        name, value = item.split("=")
        fixed[name] = float(value)
    res = fit(model, fixed=fixed)
    if args.starts:
        found = find_minima(model, fixed=fixed, starts=args.starts)
        res = found[0]["result"]
    print("\nparameters:\n" + res.table())
    print("\nleast-constrained directions:\n" + res.weakest_directions(3))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"card": args.card, "fixed": fixed, "converged": res.converged, "message": res.message,
                       "nll": res.nll, "edm": res.edm, "warnings": res.warnings,
                       "parameters": {n: {"value": float(v), "error": float(e)}
                                      for n, v, e in zip(res.names, res.values, res.errors)},
                       "covariance": np.asarray(res.covariance).tolist()}, fh, indent=1, default=_plain)
        print(f"\nwrote {args.json}")
    return 0 if res.converged else 2


if __name__ == "__main__":
    sys.exit(main())
