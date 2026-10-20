"""cardfit command line.

    python -m cardfit summary <card>
    python -m cardfit lint    <card> [--max-kappa 3]
    python -m cardfit fit     <card> [--fix r=0] [--starts N] [--json out.json]

`fit` prints every step (minimiser, Newton refinement, Hessian), the parameters, the least-constrained
directions, and any warnings. With --starts N it also fits from N random starting points and lists every
distinct minimum, best first: more than one means a single fit can stop in the wrong place.
"""
import argparse
import json
import sys

import numpy as np

from . import load, read, fit, find_minima
from .lint import lint


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cardfit", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("summary", "lint", "fit"):
        p = sub.add_parser(name)
        p.add_argument("card")
        p.add_argument("--mass", default="120", help="value of $MASS in shapes lines (default 120)")
        if name == "lint":
            p.add_argument("--max-kappa", type=float, default=3.0)
        if name == "fit":
            p.add_argument("--fix", action="append", default=[], help="name=value, e.g. r=0 for a background-only fit")
            p.add_argument("--starts", type=int, default=0, help="also fit from N random starting points")
            p.add_argument("--json", help="write the result here")
    args = ap.parse_args(argv)

    if args.command == "summary":
        print(read(args.card).summary())
        return 0
    model = load(args.card, mass=args.mass)
    if args.command == "lint":
        findings = lint(model, max_kappa=args.max_kappa)
        print(read(args.card).summary())
        print("\n".join(f"- {f}" for f in findings) if findings else "no findings")
        return 1 if findings else 0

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
                       "covariance": np.asarray(res.covariance).tolist()}, fh, indent=1)
        print(f"\nwrote {args.json}")
    return 0 if res.converged else 2


if __name__ == "__main__":
    sys.exit(main())
