"""Fit a datacard with combine-fit and compare with Combine's FitDiagnostics result (from extract_fitdiagnostics.py).

    python references/compare_with_combine.py <datacard.txt> <fitdiagnostics.json> [--fit fit_b]

Prints, for every parameter, combine-fit's and Combine's value and error and their difference; then the post-fit
total background per channel. Exits non-zero if any value differs by more than 0.01 (in units of the
parameter's error) or any channel total by more than 1e-4 relative.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import combine_fit  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("card")
ap.add_argument("reference")
ap.add_argument("--fit", default="fit_b")
ap.add_argument("--value-tol", type=float, default=0.01, help="max |difference| / error for values")
ap.add_argument("--start-at-reference", action="store_true", help="start the fit at Combine's best-fit point")
ap.add_argument("--yield-tol", type=float, default=1e-4, help="max relative difference of channel totals")
args = ap.parse_args()

ref = json.load(open(args.reference))[args.fit]
card = combine_fit.read(args.card)
print(card.summary())
model = combine_fit.Model(card)
fixed = {name: value for name, value in ref["constant"].items() if name in model.names}
start = None
if args.start_at_reference:
    start = model.initial.copy()
    for i, n in enumerate(model.names):
        if n in ref["parameters"]:
            start[i] = ref["parameters"][n]["value"]
res = combine_fit.fit(model, fixed=fixed, start=start)

print(f"\nCombine {args.fit}: status {ref['status']}, covQual {ref['covQual']}, edm {ref['edm']:.3g}")
print(f"{'parameter':36s} {'combine-fit':>18s} {'Combine':>18s} {'diff/err':>9s} {'err ratio':>9s}")
worst_value = 0.0
for i, name in enumerate(res.names):
    r = ref["parameters"].get(name)
    if r is None:
        print(f"{name:36s} {res.values[i]:+9.4f}±{res.errors[i]:.4f}   (not in Combine's result)")
        continue
    dv = (res.values[i] - r["value"]) / r["error"]
    worst_value = max(worst_value, abs(dv))
    print(f"{name:36s} {res.values[i]:+9.4f}±{res.errors[i]:.4f} {r['value']:+9.4f}±{r['error']:.4f} "
          f"{dv:+9.4f} {res.errors[i] / r['error']:9.4f}")
missing = set(ref["parameters"]) - set(res.names)
if missing:
    print("in Combine's result but not combine-fit's:", ", ".join(sorted(missing)))

shapes = json.load(open(args.reference)).get("shapes_" + args.fit, {})
worst_yield = 0.0
if shapes:
    full = model.initial.copy()
    for name, value in fixed.items():
        full[model.names.index(name)] = value
    full[[model.names.index(n) for n in res.names]] = res.values
    mine = dict(zip(model.bins, model.bin_yields(full, signal=False)))
    rel = {b: abs(mine[b] / shapes[b]["total_background"][0][0] - 1) for b in model.bins if b in shapes}
    worst = sorted(rel, key=rel.get, reverse=True)[:5]
    worst_yield = rel[worst[0]]
    print(f"\npost-fit total background, {len(rel)} channels: largest relative differences")
    for b in worst:
        print(f"  {b:55s} combine-fit {mine[b]:.6g}  Combine {shapes[b]['total_background'][0][0]:.6g}  ({rel[b]:.2e})")

ok = worst_value <= args.value_tol and worst_yield <= args.yield_tol
print(f"\nlargest value difference {worst_value:.4f} error(s), largest yield difference {worst_yield:.2e}: "
      + ("AGREE" if ok else "DISAGREE"))
sys.exit(0 if ok else 1)
