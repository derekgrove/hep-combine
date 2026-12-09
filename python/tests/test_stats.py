"""Limits, significance, diagnostics, impacts and plots against answers known in closed form."""
import json

import numpy as np
import pytest
from scipy.optimize import brentq

import hep_combine_ref
from hep_combine_ref.stats import limits, significance
from hep_combine_ref.diagnostics import fit_diagnostics, prepost_csv, garwood
from hep_combine_ref.impacts import impacts
from hep_combine_ref.zscore import bin_z


def one_bin(tmp_path, n, s, b, lnn=None):
    syst = f"\nunc lnN {lnn} {lnn}" if lnn else ""
    path = tmp_path / "one.txt"
    path.write_text(f"bin a\nobservation {n}\nbin a a\nprocess sig bkg\nprocess 0 1\nrate {s} {b}{syst}\n")
    return hep_combine_ref.Model(hep_combine_ref.read(str(path)))


def test_expected_significance_matches_the_asimov_formula(tmp_path):
    s, b = 7.0, 20.0
    z = significance(one_bin(tmp_path, 20, s, b), expected=True, log=lambda *a: None)["significance"]
    assert z == pytest.approx(np.sqrt(2 * ((s + b) * np.log(1 + s / b) - s)), rel=1e-6)


def test_observed_significance_of_an_excess(tmp_path):
    n, s, b = 35, 10.0, 20.0
    z = significance(one_bin(tmp_path, n, s, b), log=lambda *a: None)["significance"]
    # best fit mu = (n - b) / s; q0 = 2 (n log(n / b) - (n - b))
    assert z == pytest.approx(np.sqrt(2 * (n * np.log(n / b) - (n - b))), rel=1e-6)


def test_deficit_has_zero_significance(tmp_path):
    assert significance(one_bin(tmp_path, 12, 5.0, 20.0), log=lambda *a: None)["significance"] == 0.0


def test_median_expected_limit_without_systematics(tmp_path):
    """No nuisances: q_A(mu) = 2 (mu s - b log(1 + mu s / b)) on the background-only Asimov; median at q_A = 1.96^2."""
    s, b = 5.0, 20.0
    out = limits(one_bin(tmp_path, 20, s, b), log=lambda *a: None)
    q = lambda mu: 2 * (mu * s - b * np.log(1 + mu * s / b))                    # noqa: E731
    median = brentq(lambda mu: q(mu) - 1.959963984540054 ** 2, 1e-6, 100)
    assert out["exp0"] == pytest.approx(median, rel=1e-5)
    assert out["exp-2"] < out["exp-1"] < out["exp0"] < out["exp+1"] < out["exp+2"]
    assert out["obs"] == pytest.approx(out["exp0"], rel=1e-3)          # data = background exactly


def test_systematics_weaken_the_limit(tmp_path):
    plain = limits(one_bin(tmp_path, 20, 5.0, 20.0), log=lambda *a: None)["exp0"]
    with_unc = limits(one_bin(tmp_path, 20, 5.0, 20.0, lnn=1.3), log=lambda *a: None)["exp0"]
    assert with_unc > plain


def test_diagnostics_and_csv(tmp_path):
    m = one_bin(tmp_path, 30, 5.0, 20.0, lnn=1.2)
    d = fit_diagnostics(m, log=lambda *a: None)
    post = d["fit_b"]["bins"]["a"]["total_background"]
    pre = d["prefit"]["bins"]["a"]["total_background"]
    assert pre[0] == pytest.approx(20.0)
    assert pre[1] == pytest.approx(20.0 * np.log(1.2), rel=1e-6)       # linear: b x log(kappa)
    assert post[0] > 20.0                                                  # pulled up towards 30
    csv = tmp_path / "out.csv"
    z = prepost_csv(d, csv)
    rows = csv.read_text().splitlines()
    assert rows[0].startswith("RegionName BinNumber")
    assert rows[1].split()[0] == "a" and open(z).read().startswith("1 a ")


def test_garwood_interval():
    lo, hi = garwood(131)
    assert np.sqrt(0.5 * (lo * lo + hi * hi)) == pytest.approx(11.9642, abs=5e-4)    # Combine's data_err for 131


def test_bin_z_signs():
    assert bin_z(40, 20.0, 1.0)[0] > 3
    assert bin_z(5, 20.0, 1.0)[0] < -3
    assert bin_z(20, 20.0, 1.0)[0] == 0.0


def test_impacts_shape(tmp_path):
    m = one_bin(tmp_path, 30, 8.0, 20.0, lnn=1.1)
    imp = impacts(m, log=lambda *a: None)
    assert imp["POIs"][0]["name"] == "r"
    lo, best, hi = imp["POIs"][0]["fit"]
    assert lo < best < hi and best == pytest.approx(10 / 8, rel=1e-3)
    (p,) = imp["params"]
    assert p["name"] == "unc" and p["type"] == "Gaussian" and p["impact_r"] > 0


def test_limit_map_and_bands(tmp_path):
    pytest.importorskip("matplotlib")
    from hep_combine_ref import plots
    lim = {}
    for mp in (100, 200, 300, 400):
        for dm in (10, 40, 80):
            r = (mp / 200) ** 2 * (40 / dm) ** 0.5
            lim[f"SMS_X_SMS_{mp * 100}_{(mp - dm) * 100}"] = {"exp0": r, "exp+1": 1.4 * r, "exp-1": 0.7 * r,
                                                            "exp+2": 2 * r, "exp-2": 0.5 * r, "obs": 1.1 * r}
    plots.limit_map(lim, tmp_path / "map.png")
    plots.limit_bands({k: v for k, v in lim.items() if "_SMS_30000_" in k}, tmp_path / "bands.png")
    assert (tmp_path / "map.png").stat().st_size > 10000 and (tmp_path / "bands.png").exists()
    assert plots.masses("SMS_TChiWZ_Run2_SMS_50000_45000") == (500.0, 450.0)
    assert plots.masses("3000260.0") == (300.0, 260.0)
