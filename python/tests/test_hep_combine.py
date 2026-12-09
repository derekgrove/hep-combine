"""Tests: the parser, Combine's interpolation, the gradient, and a fit with a known answer."""
import numpy as np
import pytest

import hep_combine_ref
from hep_combine_ref.model import h

CARD = """\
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


@pytest.fixture
def card(tmp_path):
    path = tmp_path / "card.txt"
    path.write_text(CARD)
    return hep_combine_ref.read(str(path))


def test_parse(card):
    assert card.bins == ["A", "B"]
    assert card.observation == {"A": 12, "B": 30}
    assert card.signals == {"sig"}
    jes = card.lognormals[1]
    assert jes.effects[("A", "sig")] == (0.9, 1.2)
    assert jes.effects[("B", "sig")] == pytest.approx((1 / 1.1, 1.1))
    assert ("B", "bkg") not in jes.effects
    assert card.rate_params[0].bounds == (0, 5)


def test_unsupported_line_is_an_error(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text(CARD + "x  lnU  1.5 - - -\n")
    with pytest.raises(hep_combine_ref.DatacardError, match="lnU"):
        hep_combine_ref.read(str(path))


def test_interpolation_matches_combine_endpoints():
    """At theta = +-1 the factor is exactly kappa_up / kappa_down; h is C2 at the joins."""
    assert h(1.0) == pytest.approx(1.0) and h(-1.0) == pytest.approx(-1.0)
    eps = 1e-6
    assert (h(1.0) - h(1.0 - eps)) / eps == pytest.approx(0.0, abs=1e-5)


def test_gradient(card):
    m = hep_combine_ref.Model(card)
    p = m.initial + np.array([0.3, -0.7, 0.2, 0.4])
    _, g = m.nll_and_grad(p)
    num = [(m.nll(p + e) - m.nll(p - e)) / 2e-6 for e in np.eye(len(p)) * 1e-6]
    assert np.allclose(g, num, atol=1e-4)


def test_factors_at_plus_minus_one(card):
    m = hep_combine_ref.Model(card)
    p = m.initial.copy()
    p[1] = 1.0
    assert m.cell_yields(p)[0] == pytest.approx(2.0 * 1.2)
    p[1] = -1.0
    assert m.cell_yields(p)[0] == pytest.approx(2.0 * 0.9)


def test_fit_one_bin_known_answer(tmp_path):
    """One bin, one free normalisation, no constraint: the best fit makes the expectation equal the count."""
    path = tmp_path / "one.txt"
    path.write_text("bin a\nobservation 37\nbin a\nprocess b\nprocess 1\nrate 20\nmu rateParam a b 1\n")
    m = hep_combine_ref.Model(hep_combine_ref.read(str(path)))
    r = hep_combine_ref.fit(m, fixed={"r": 0}, log=lambda *a: None)
    assert r.converged
    assert r.values[0] == pytest.approx(37 / 20, rel=1e-6)
    assert r.errors[0] == pytest.approx(np.sqrt(37) / 20, rel=1e-4)
