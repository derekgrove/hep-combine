"""The Python reference's limits, significances, diagnostics, impacts and z-scores on small synthetic cards, which
tests/stats.rs compares the Rust crate with.

    cd python && python ../references/stats_oracle.py > ../references/oracle_stats.json
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python"))
import hep_combine_ref  # noqa: E402
from hep_combine_ref.diagnostics import fit_diagnostics, prepost_csv, yields, garwood, _full_cov  # noqa: E402
from hep_combine_ref.impacts import impacts  # noqa: E402
from hep_combine_ref.stats import limits, significance  # noqa: E402
from hep_combine_ref.zscore import bin_z, zscores, table  # noqa: E402

quiet = lambda *a: None  # noqa: E731


def one_bin(n, s, b, lnn=None):
    syst = f"\nunc lnN {lnn} {lnn}" if lnn else ""
    return f"bin a\nobservation {n}\nbin a a\nprocess sig bkg\nprocess 0 1\nrate {s} {b}{syst}\n"


TWO_BIN = """\
imax 2 number of bins
jmax 1
kmax *
---
bin          A     B
observation  12    30
---
bin          A     A     B     B
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         2.0   10.0  1.0   25.0
---
lumi    lnN  1.025 1.025 1.025 1.025
jes     lnN  0.9/1.2  0.95/1.04  1.1  -
norm    rateParam B bkg 1 [0,5]
norm    param 1.0 0.2
"""

CARDS = {
    "one_bin": one_bin(20, 5.0, 20.0),
    "one_bin_lnn": one_bin(30, 8.0, 20.0, 1.1),
    "excess": one_bin(35, 10.0, 20.0, 1.2),
    "two_bin": TWO_BIN,
    "mcstats": None,                      # tests/vectors/mcstats.txt (autoMCStats, a bin observing 0)
}


def as_list(ys):
    nu, err = ys["cell"]
    return {"cells": [[float(v), float(e)] for v, e in zip(nu, err)],
            "bins": {k: [[float(v), float(e)] for v, e in zip(*ys["bins"][k])] for k in ys["bins"]}}


def model_of(name, text, tmp):
    if text is None:
        return hep_combine_ref.load(str(root / "tests/vectors/mcstats.txt"), log=quiet), str(root / "tests/vectors/mcstats.txt")
    path = Path(tmp) / f"{name}.txt"
    path.write_text(text)
    return hep_combine_ref.Model(hep_combine_ref.read(str(path))), None


def attempt(f):
    try:
        return f()
    except Exception as e:                                  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


out = {"cards": {}}
with tempfile.TemporaryDirectory() as tmp:
    for name, text in CARDS.items():
        m, path = model_of(name, text, tmp)
        entry = {"card": text, "path": "tests/vectors/mcstats.txt" if path else None, "names": m.names}
        # a step the Python reference cannot do is recorded as {"error": message}
        entry["limits"] = attempt(lambda: limits(m, log=quiet))
        entry["limits_blind_90"] = attempt(lambda: limits(m, cl=0.90, prefit_asimov=True, observed=False, log=quiet))
        entry["significance"] = attempt(lambda: significance(m, log=quiet))
        entry["significance_expected"] = attempt(lambda: significance(m, expected=True, log=quiet))
        d = fit_diagnostics(m, log=quiet)
        prefit_params = m.initial.copy()
        prefit_params[: m.n_lnn] = m.gobs[: m.n_lnn]
        prior = np.zeros((len(m.names), len(m.names)))
        for k, (_, sd, su) in m.constraint.items():
            prior[k, k] = (0.5 * (sd + su)) ** 2
        fb = hep_combine_ref.fit(m, fixed={"r": 0.0}, log=quiet)
        cov = _full_cov(m, fb)
        entry["diagnostics"] = {
            "json": d,
            "prefit_point": prefit_params.tolist(),
            "yields_prefit": as_list(yields(m, prefit_params, prior, prefit=True)),
            "fit_b_point": fb.point.tolist(),
            "fit_b_covariance": cov.tolist(),
            "yields_fit_b": as_list(yields(m, fb.point, cov)),
        }
        csv = Path(tmp) / f"{name}.csv"
        zpath = prepost_csv(d, csv)
        entry["diagnostics"]["csv"] = csv.read_text()
        entry["diagnostics"]["zscore_input"] = Path(zpath).read_text()
        entry["diagnostics"]["zscores_txt"] = table(zscores(d)) + "\n"
        entry["impacts"] = attempt(lambda: impacts(m, log=quiet))
        entry["impacts_expected"] = attempt(lambda: impacts(m, expect_signal=1.0, log=quiet))
        out["cards"][name] = entry

    # toys: one card, many draws (statistical comparison only)
    m, _ = model_of("one_bin_lnn", CARDS["one_bin_lnn"], tmp)
    fb = hep_combine_ref.fit(m, fixed={"r": 0.0}, log=quiet)
    out["toys"] = {"card": "one_bin_lnn", "toys": 4000,
                   "fit_b": as_list(yields(m, fb.point, _full_cov(m, fb), toys=4000, seed=7))}

out["bin_z"] = [[n, b, s, *bin_z(n, b, s)] for n, b, s in
                [(40, 20.0, 1.0), (5, 20.0, 1.0), (20, 20.0, 1.0), (0, 3.0, 0.5), (1, 0.2, 0.3), (131, 100.0, 8.0),
                 (3, 12.5, 4.0), (1000, 900.0, 30.0), (7, 7.538, 0.193)]]
out["garwood"] = [[n, *garwood(n)] for n in (0, 1, 2, 5, 10, 131, 1000, 2.2944)]


def plain(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def nan_to_null(o):
    """NaN as JSON null (as serde_json writes it)."""
    if isinstance(o, dict):
        return {k: nan_to_null(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [nan_to_null(v) for v in o]
    if isinstance(o, np.ndarray):
        return nan_to_null(o.tolist())
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and o != o:
        return None
    return o


print(json.dumps(nan_to_null(out), indent=1, default=plain, allow_nan=False))
