import warnings

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from pypmx import eigen
from pypmx.drugs import ClementsKetamine, DominoKetamine, HijaziKetamine
from pypmx.tci import TCI

# Absalom 2007 Table 1: V1 (ml/kg) and micro rate constants (1/min)
TABLE1 = {
    "Domino": (DominoKetamine, {}, 63.0,
               {"k10": 0.4381, "k12": 0.5921, "k13": 0.5900, "k21": 0.2470, "k31": 0.0146}),
    "Clements 125": (ClementsKetamine, {"bolus": 125}, 1245.5,
                     {"k10": 0.0131, "k12": 0.0219, "k21": 0.0132}),
    "Clements 250": (ClementsKetamine, {"bolus": 250}, 1752.2,
                     {"k10": 0.0109, "k12": 0.0186, "k21": 0.0137}),
    "Hijazi": (HijaziKetamine, {}, 1080.0, {"k10": 0.0333, "k12": 0.0088, "k21": 0.0030}),
}  # fmt: skip


def make(name, weight=70):
    cls, opts, _, _ = TABLE1[name]
    return cls({"weight": weight}, **opts)


@pytest.mark.parametrize("weight", [55, 70, 102])
@pytest.mark.parametrize("name", list(TABLE1))
def test_table1(name, weight):
    _, _, v1, ks = TABLE1[name]
    p = make(name, weight).pk
    assert p.V1 == pytest.approx(v1 * weight / 1000)
    for k, value in ks.items():
        assert getattr(p, k) == pytest.approx(value), k
    assert p.n_cmt == (3 if "k13" in ks else 2)
    assert p.ke0 == 0


def test_default_weight_and_option():
    np.testing.assert_equal(ClementsKetamine().pk, make("Clements 250").pk)
    assert ClementsKetamine().bolus == 250
    assert "bolus=125" in repr(make("Clements 125"))
    with pytest.raises(ValueError, match="bolus"):
        ClementsKetamine(bolus=200)


def test_no_covariate_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name in TABLE1:
            make(name, weight=150)


@pytest.mark.parametrize("name", list(TABLE1))
def test_simulate_bolus_matches_solve_ivp(name):
    m = make(name, weight=80)
    n = m.pk.n_cmt
    t = np.linspace(0, 1440, 1441)
    y0 = [1.0] + [0.0] * (n - 1)
    cp = m.simulate([0.0], [0.0], t, y0=y0).cp
    sol = solve_ivp(m.ode, (0, 1440), y0, t_eval=t, args=(lambda t: 0.0,),
                    method="LSODA", rtol=1e-10, atol=1e-14)  # fmt: skip
    np.testing.assert_allclose(sol.y[0] / m.pk.V1, cp, rtol=1e-6, atol=1e-12)


def tci_dose_15min_mg(m, target=100.0):
    r = TCI(m, delta_seconds=10, target="plasma").run([target] * 90)
    return r.rate.sum() * 10 / 1000  # ug/s * s -> mg


def test_domino_15min_tci_dose():
    """Absalom 2007, Methods: Domino at 100 ng/ml, 70 kg, gives 7.9 mg in 15 min."""
    assert tci_dose_15min_mg(make("Domino")) == pytest.approx(7.9, rel=0.03)


@pytest.mark.parametrize("name", ["Clements 125", "Clements 250", "Hijazi"])
def test_comparators_give_more_early_drug(name):
    """Absalom 2007: the comparators have a larger V1 and give more drug early."""
    assert tci_dose_15min_mg(make(name)) > tci_dose_15min_mg(make("Domino"))


def terminal_half_life(m):
    rates = eigen.eigendecomposition(m.system_matrix, m.input_matrix).lambdas
    assert len(rates) == m.pk.n_cmt  # no effect site
    return np.log(2) / rates[0]


def test_clements_half_life():
    """Clements 1981 abstract: elimination half-life 186 min."""
    assert terminal_half_life(make("Clements 250")) == pytest.approx(186, rel=0.03)
    assert terminal_half_life(make("Clements 125")) == pytest.approx(186, rel=0.05)


def test_hijazi_clearance_and_half_life():
    """Hijazi 2003 abstract: CL 36.0 ml/min/kg, elimination half-life 4.9 h."""
    m = make("Hijazi", weight=80)
    assert m.pk.CL / 80 * 1000 == pytest.approx(36.0, rel=0.01)
    assert terminal_half_life(m) / 60 == pytest.approx(4.9, rel=0.03)
