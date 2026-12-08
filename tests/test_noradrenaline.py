"""Noradrenaline models: Joachim (Noradrenaline) and Li (LiNoradrenaline)."""

import warnings
from math import exp, log

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from pypmx.drugs import JoachimNoradrenaline, LiNoradrenaline, Noradrenaline
from pypmx.drugs.noradrenaline import MW_NORADRENALINE_TARTRATE

UG = MW_NORADRENALINE_TARTRATE / 1000  # µg of tartrate per nmol
from pypmx.pk import LinearPKModel
from pypmx.utils import continuize_order_zero

INFU_TIME = np.array([0.0, 2.0, 60.0])
INFU_RATE = np.array([40.0, 20.0, 0.0])  # nmol/min
T = np.linspace(0, 240, 481)


def test_structure_and_scaling():
    m = Noradrenaline()
    assert isinstance(m, LinearPKModel)
    assert m.pk.n_cmt == 2 and m.pk.has_effect_site and m.n_states == 3
    assert m.pk == m.pk._replace(V1=1.08, V2=1.39, CL=1.49, Q2=0.319, ke0=1.29)
    assert m.lag == pytest.approx(0.546 - 0.188)

    heavy = Noradrenaline({"weight": 140})
    assert heavy.pk.V1 == pytest.approx(2 * 1.08)
    assert heavy.pk.CL == pytest.approx(2**0.75 * 1.49)
    assert heavy.pk.ke0 == pytest.approx(2**0.25 * 1.29)
    assert heavy.parameters.EPROD == pytest.approx(2**0.75 * 1.36)
    # Endogenous concentration EPROD/CL is weight-independent
    assert heavy.steady_state()[0] / heavy.pk.V1 == pytest.approx(1.36 / 1.49)


def test_baseline_stays_at_endogenous_steady_state():
    m = Noradrenaline()
    y0 = m.steady_state()
    cp_endo = 1.36 / 1.49
    np.testing.assert_allclose(y0, [cp_endo * 1.08, cp_endo * 1.39, cp_endo])
    pred = m.simulate([0.0], [0.0], T)
    assert pred.ce is not None and pred.effect is not None
    np.testing.assert_allclose(pred.cp, cp_endo, rtol=1e-12)
    np.testing.assert_allclose(pred.ce, cp_endo, rtol=1e-12)
    p = m.parameters
    map0 = p.E0 + p.EMAX * cp_endo**p.GAMMA / (p.EC50**p.GAMMA + cp_endo**p.GAMMA)
    np.testing.assert_allclose(pred.effect, map0, rtol=1e-12)
    assert 55.8 < map0 < 60  # endogenous NA barely raises MAP above E0


def test_simulate_matches_solve_ivp_with_lag():
    m = Noradrenaline({"weight": 30})
    pred = m.simulate(INFU_TIME, INFU_RATE, T)
    sol = solve_ivp(
        m.ode,
        (0, T[-1]),
        m.steady_state(),
        t_eval=T,
        args=(continuize_order_zero(INFU_TIME, INFU_RATE),),
        method="LSODA",
        rtol=1e-10,
        atol=1e-12,
    )
    assert sol.success
    np.testing.assert_allclose(pred.states, sol.y.T, rtol=1e-6, atol=1e-9)
    assert pred.effect is not None
    np.testing.assert_allclose(pred.effect, m.pd(sol.y[2]), rtol=1e-6)


def test_lag_shifts_response():
    m = Noradrenaline()
    no_lag = m.with_parameters(PKLAG=0.0, PDLAG=0.0)
    assert no_lag.lag == 0 and m.lag > 0
    assert no_lag.pk == m.pk
    lagged = m.simulate(INFU_TIME, INFU_RATE, T + m.lag)
    ref = no_lag.simulate(INFU_TIME, INFU_RATE, T)
    np.testing.assert_allclose(lagged.cp, ref.cp, rtol=1e-10)
    assert lagged.effect is not None and ref.effect is not None
    np.testing.assert_allclose(lagged.effect, ref.effect, rtol=1e-10)
    # Nothing happens before the lag has elapsed
    early = m.simulate(INFU_TIME, INFU_RATE, [0.0, 0.9 * m.lag])
    np.testing.assert_allclose(early.cp, 1.36 / 1.49, rtol=1e-12)


def test_infusion_response_is_reasonable():
    m = Noradrenaline()
    pred = m.simulate(INFU_TIME, INFU_RATE, T)
    assert pred.effect is not None
    cp_endo = 1.36 / 1.49
    # Near steady state at 60 min: Cp ≈ (EPROD + rate)/CL
    i60 = np.searchsorted(T, 60.0)
    assert pred.cp[i60] == pytest.approx(cp_endo + 20.0 / 1.49, rel=0.02)
    # MAP rises with the infusion, peaks below E0 + Emax, and washes out
    assert pred.effect.max() > pred.effect[0] + 10
    assert pred.effect.max() < 55.8 + 200
    assert pred.effect[-1] == pytest.approx(pred.effect[0], rel=1e-3)


def test_with_parameters():
    m = Noradrenaline()
    m2 = m.with_parameters(CL=2.0, EPROD=2.0, E0=60.0)
    assert m2.pk.CL == 2.0 and m2.parameters.EPROD == 2.0
    assert m2.steady_state()[2] == pytest.approx(1.0)
    assert m2.pd(0.0) == pytest.approx(60.0)
    assert m.pk.CL == pytest.approx(1.49) and m.parameters.E0 == 55.8
    with pytest.raises(ValueError):
        m.with_parameters(nonsense=1.0)


def test_repr():
    assert Noradrenaline is JoachimNoradrenaline
    assert (
        repr(Noradrenaline({"weight": 80}))
        == "Joachim({'weight': 80}, amount_unit='nmol')"
    )
    assert repr(LiNoradrenaline(amount_unit="ug")) == (
        "Li({'weight': 70, 'age': 35, 'cp_propofol': 0.0}, amount_unit='ug')"
    )


def test_amount_unit_ug():
    # 5 ug/h of tartrate is 0.2471 nmol/min
    assert 5 / 60 / UG == pytest.approx(0.2471, abs=1e-4)
    # Labelling: 1 mg of tartrate is equivalent to 0.5 mg of base (169.18 g/mol)
    assert 1000 / UG * 169.18 / 1e6 == pytest.approx(0.5, rel=0.01)  # mg
    nmol = Noradrenaline({"weight": 60})
    ug = Noradrenaline({"weight": 60}, amount_unit="ug")
    assert nmol.units.cp == "nmol/l" and ug.units.cp == "ug/l"
    assert ug.parameters.EPROD == pytest.approx(UG * nmol.parameters.EPROD)
    a = nmol.simulate(INFU_TIME, INFU_RATE, T)
    b = ug.simulate(INFU_TIME, UG * INFU_RATE, T)
    assert a.ce is not None and b.ce is not None
    assert a.effect is not None and b.effect is not None
    np.testing.assert_allclose(b.cp, UG * a.cp, rtol=1e-10)
    np.testing.assert_allclose(b.ce, UG * a.ce, rtol=1e-10)
    np.testing.assert_allclose(b.effect, a.effect, rtol=1e-10)
    assert ug.with_parameters(E0=50.0).units.cp == "ug/l"
    with pytest.raises(ValueError):
        Noradrenaline(amount_unit="ng")
    with pytest.raises(ValueError):
        LiNoradrenaline(amount_unit="ng")


# ---- Li et al. Clin Pharmacokinet 2024 -------------------------------------

LI_EPROD = 497.7 / 169.18  # nmol/min (paper: 497.7 ng/min of base)


def test_li_structure_and_covariates():
    m = LiNoradrenaline()
    assert isinstance(m, LinearPKModel)
    assert m.pk.n_cmt == 2 and not m.pk.has_effect_site and m.n_states == 2
    assert m.pk == m.pk._replace(V1=2.4, V2=3.6, CL=2.1, Q2=0.6)
    assert m.parameters.EPROD == pytest.approx(2.942, abs=1e-3)
    assert m.lag == pytest.approx(13.7 / 60)

    with pytest.warns(UserWarning, match="weight"):
        heavy = LiNoradrenaline({"weight": 140})
    assert heavy.pk.V1 == pytest.approx(2 * 2.4)
    assert heavy.pk.V2 == pytest.approx(2 * 3.6)
    assert heavy.pk.CL == pytest.approx(2**0.75 * 2.1)
    assert heavy.pk.Q2 == pytest.approx(2**0.75 * 0.6)
    assert heavy.parameters.EPROD == pytest.approx(2**0.75 * LI_EPROD)
    assert heavy.lag == pytest.approx(2**0.25 * 13.7 / 60)

    # 10 years older: about 3 % lower CL
    assert LiNoradrenaline({"age": 45}).pk.CL == pytest.approx(2.1 * exp(-0.0344))
    # Median propofol concentration 3.53 ug/ml: 11.8 % lower CL
    ga = LiNoradrenaline({"cp_propofol": 3.53})
    assert ga.pk.CL / 2.1 == pytest.approx(1 - 0.118, abs=5e-4)


def test_li_covariate_range_warning():
    with pytest.warns(UserWarning, match="weight"):
        LiNoradrenaline({"weight": 120})
    with pytest.warns(UserWarning, match="age"):
        LiNoradrenaline({"age": 80})


def test_li_baseline():
    m = LiNoradrenaline()
    pred = m.simulate([0.0], [0.0], T)
    assert pred.ce is None and pred.effect is None
    # Typical awake baseline 1.40 nmol/L (Table 2: medians 1.40-1.97)
    np.testing.assert_allclose(pred.cp, LI_EPROD / 2.1, rtol=1e-12)
    assert pred.cp[0] == pytest.approx(1.40, abs=0.01)


def test_li_simulate_matches_solve_ivp_with_lag():
    m = LiNoradrenaline({"weight": 60, "age": 60, "cp_propofol": 3.0})
    pred = m.simulate(INFU_TIME, INFU_RATE, T)
    sol = solve_ivp(
        m.ode,
        (0, T[-1]),
        m.steady_state(),
        t_eval=T,
        args=(continuize_order_zero(INFU_TIME, INFU_RATE),),
        method="LSODA",
        rtol=1e-10,
        atol=1e-12,
    )
    assert sol.success
    np.testing.assert_allclose(pred.states, sol.y.T, rtol=1e-6, atol=1e-9)


def test_li_table2_step_up_under_anaesthesia():
    # 35-50 y group (median 72.3 kg, 39.5 y), median propofol 3.53 ug/ml,
    # 15 min steps of 0.04-0.20 ug/kg/min. Table 2 medians at each step end.
    weight = 72.3
    m = LiNoradrenaline({"weight": weight, "age": 39.5, "cp_propofol": 3.53})
    doses = np.array([0.04, 0.08, 0.12, 0.16, 0.20])  # ug/kg/min
    times = 15.0 * np.arange(6)
    # The study doses are mass of base (169.18 g/mol)
    rates = np.append(doses * weight * 1000 / 169.18, 0.0)  # nmol/min
    cp = m.simulate(times, rates, times[1:]).cp
    np.testing.assert_allclose(cp, [10.80, 21.44, 30.33, 40.06, 51.08], rtol=0.15)


def test_li_amount_unit_ug():
    nmol = LiNoradrenaline({"cp_propofol": 2.0})
    ug = LiNoradrenaline({"cp_propofol": 2.0}, amount_unit="ug")
    assert ug.units.cp == "ug/l" and ug.pk == nmol.pk
    a = nmol.simulate(INFU_TIME, INFU_RATE, T)
    b = ug.simulate(INFU_TIME, UG * INFU_RATE, T)
    np.testing.assert_allclose(b.cp, UG * a.cp, rtol=1e-10)
    baseline = LiNoradrenaline(amount_unit="ug").simulate([0], [0], [0]).cp[0]
    assert baseline == pytest.approx(UG * LI_EPROD / 2.1)


def test_li_iiv():
    m = LiNoradrenaline()
    assert m.omega is not None
    assert m.omega.names == ("CL", "V1", "V2", "EPROD")
    ind = m.with_eta({"CL": log(2), "EPROD": log(3)})
    assert ind.pk.CL == pytest.approx(2 * 2.1)
    assert ind.parameters.EPROD == pytest.approx(3 * LI_EPROD)
    assert ind.simulate([0], [0], [0]).cp[0] == pytest.approx(1.5 * LI_EPROD / 2.1)
    s = m.sample(np.random.default_rng(1))
    assert s.pk.Q2 == m.pk.Q2 and s.lag == m.lag
    assert s.pk.CL != m.pk.CL


# ---- Both models ------------------------------------------------------------

BOTH = [JoachimNoradrenaline, LiNoradrenaline]


@pytest.mark.parametrize("cls", BOTH, ids=lambda c: c.__name__)
def test_common_conventions(cls):
    m = cls()
    assert m.units.time == "min" and m.units.cp == "nmol/l"
    assert m.thetas.weight_ref == 70
    assert m.thetas._fields[:5] == ("V1", "V2", "CL", "Q", "EPROD")
    assert m.pk.n_cmt == 2 and m.lag > 0
    # Starts and stays at the endogenous steady state Cp = EPROD/CL
    cp = m.simulate([0.0], [0.0], T).cp
    np.testing.assert_allclose(cp, m.parameters.EPROD / m.pk.CL, rtol=1e-12)
    # Same allometric exponents on volumes, CL, Q and EPROD
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Li: outside the studied weight range
        heavy = cls({"weight": 140})
    assert heavy.pk.V1 / m.pk.V1 == pytest.approx(2)
    assert heavy.pk.V2 / m.pk.V2 == pytest.approx(2)
    assert heavy.pk.CL / m.pk.CL == pytest.approx(2**0.75)
    assert heavy.pk.Q2 / m.pk.Q2 == pytest.approx(2**0.75)
    assert heavy.parameters.EPROD / m.parameters.EPROD == pytest.approx(2**0.75)


@pytest.mark.parametrize("cls", BOTH, ids=lambda c: c.__name__)
def test_common_amount_unit(cls):
    nmol, ug = cls(), cls(amount_unit="ug")
    assert ug.amount_unit == "ug" and ug.units.cp == "ug/l"
    assert ug.units._replace(cp="nmol/l") == nmol.units
    assert ug.pk == nmol.pk and ug.lag == nmol.lag
    a = nmol.simulate(INFU_TIME, INFU_RATE, T)
    b = ug.simulate(INFU_TIME, UG * INFU_RATE, T)
    np.testing.assert_allclose(b.cp, UG * a.cp, rtol=1e-10)
    copy = ug.with_parameters(CL=3.0)
    assert copy.units.cp == "ug/l" and copy.amount_unit == "ug"
    assert repr(ug).endswith("amount_unit='ug')")
    with pytest.raises(ValueError):
        cls(amount_unit="ng")
