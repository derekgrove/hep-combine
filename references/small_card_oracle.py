"""The Python reference's numbers for the small autoMCStats card of the Rust tests (tests/vectors/mcstats.txt),
which tests/hep_combine.rs holds as constants.

    python references/small_card_oracle.py > references/oracle_small_card.json
"""
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python"))
import hep_combine_ref  # noqa: E402
from hep_combine_ref.lint import lint  # noqa: E402

model = hep_combine_ref.load(str(root / "tests/vectors/mcstats.txt"), log=lambda *a: None)
points = [[0.0, 0.0, 1.0, 1.0], [0.3, -0.7, 1.4, 0.5], [-1.2, 0.8, 0.6, 2.0], [0.0, 2.5, 1.0, 0.0]]
out = {"names": model.names, "bb": model.bb.tolist(), "rel_err": model.rel_err.tolist(), "points": []}
for p in points:
    nll, grad = model.nll_and_grad(hep_combine_ref.model.np.array(p))
    out["points"].append({"params": p, "nll": float(nll), "grad": grad.tolist()})
r = hep_combine_ref.fit(model, fixed={"r": 0}, log=lambda *a: None)
out["fit"] = {"nll": r.nll, "converged": bool(r.converged), "message": r.message, "values": r.values.tolist(), "errors": r.errors.tolist()}
out["lint"] = lint(model)
print(json.dumps(out, indent=1))
