import warnings

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from pypmx.drugs import SartonMorphine as Model
from pypmx.drugs.morphine import NM_TO_NG_ML
from pypmx.utils import continuize_order_zero

MALE = {"weight": 70, "sex": "m"}
FEMALE = {"weight": 70, "sex": "f"}
T = np.linspace(0, 420, 4201)


def study_regimen(weight: float, bolus_only: bool = False):
    """Bolus 100 ug/kg (as a 1-min infusion), then 30 ug/kg/h for 1 h."""
    if bolus_only:
        return [0.0, 1.0], [100.0 * weight, 0.0]
    return [0.0, 1.0, 60.0], [100.0 * weight, 30.0 * weight / 60, 0.0]


def delta_current(m: Model, bolus_only: bool = False) -> np.ndarray:
    pred = m.simulate(*study_regimen(m.covars.weight, bolus_only), T)
    assert pred.effect is not None
    return pred.effect - m.parameters.baseline


@pytest.mark.parametrize("sex", ["m", "f"])
def test_pk_appendix3(sex):
    p = Model({"weight": 80, "sex": sex}).pk
    assert p.V1 == pytest.approx(0.075 * 80)
    micro = {"k10": 0.300, "k12": 0.183, "k21": 0.087, "k13": 0.290, "k31": 0.013}
    for name, value in micro.items():
        assert getattr(p, name) == pytest.approx(value), name
    assert p.n_cmt == 3 and p.has_effect_site
    # PK has no sex covariate
    assert p._replace(ke0=0) == Model({"weight": 80}).pk._replace(ke0=0)


@pytest.mark.parametrize(
    "endpoint, sex, ke0, ac50_nm, t_half_h",
    [
        ("threshold", "m", 0.0070, 71.2, 1.6),
        ("threshold", "f", 0.0030, 41.7, 3.8),
        ("tolerance", "m", 0.0073, 76.5, 1.6),
        ("tolerance", "f", 0.0024, 32.9, 4.8),
    ],
)
def test_pd_table3(endpoint, sex, ke0, ac50_nm, t_half_h):
    m = Model({"sex": sex}, endpoint=endpoint)
    assert m.pk.ke0 == ke0
    assert m.parameters.AC50 == pytest.approx(ac50_nm * 0.28534)
    # paper half-lives are rounded to 0.1 h
    assert np.log(2) / ke0 / 60 == pytest.approx(t_half_h, rel=0.04)
    baseline = {"threshold": 21.4, "tolerance": 39.1}[endpoint]
    assert m.parameters.baseline == baseline
    # Ce = AC50 doubles the current needed for a response (Results, Fig. 6)
    assert m.pd(0.0) == pytest.approx(baseline)
    assert m.pd(m.parameters.AC50) == pytest.approx(2 * baseline)


def test_default_endpoint_is_tolerance():
    m = Model()
    assert m.endpoint == "tolerance" and m.units.effect == "mA"
    assert repr(m).endswith("endpoint='tolerance')")


def test_response_probability_fig1():
    m = Model()  # tolerance; Fig. 1 applies to both sexes
    assert m.response_probability(39.1, 0.0) == pytest.approx(0.5)
    p_above_cutoff = 1 - m.response_probability(80.0, m.parameters.AC50)
    assert p_above_cutoff == pytest.approx(0.37, abs=0.005)
    # Increasing in current, decreasing in Ce
    p = m.response_probability(np.array([20.0, 40.0, 60.0]), 10.0)
    assert np.all(np.diff(p) > 0)
    assert m.response_probability(40.0, 20.0) < m.response_probability(40.0, 5.0)


def test_cp_fig7():
    """Arterial morphine Cp is about 250 nM at 5 min, both sexes."""
    m = Model(MALE)
    cp = m.simulate(*study_regimen(70), [5.0, 60.0]).cp / NM_TO_NG_ML
    assert cp[0] == pytest.approx(250, rel=0.2)
    assert 50 < cp[1] < 150


def test_fig5_and_fig8():
    men = delta_current(Model(MALE))
    women = delta_current(Model(FEMALE))
    # Fig. 5: men's tolerance response peaks at ~25 mA around 60 min,
    # women's later (~120 min)
    assert men.max() == pytest.approx(25, rel=0.15)
    assert 50 < T[men.argmax()] < 75
    assert T[women.argmax()] > 100
    # Fig. 8B: area under the curve greater in women by a factor of ~2
    ratio = np.trapezoid(women, T) / np.trapezoid(men, T)
    assert 1.7 < ratio < 2.5
    # Fig. 8A: after a bolus only, the effect at 30 min is greater in men
    i30 = np.searchsorted(T, 30)
    m_bolus = delta_current(Model(MALE), bolus_only=True)
    f_bolus = delta_current(Model(FEMALE), bolus_only=True)
    assert m_bolus[i30] > f_bolus[i30]
    assert m_bolus.max() < 20  # Fig. 8A axis 0-20 mA


def test_simulate_matches_solve_ivp():
    m = Model(FEMALE, endpoint="threshold")
    infu_time, infu_rate = study_regimen(70)
    pred = m.simulate(infu_time, infu_rate, T)
    sol = solve_ivp(
        m.ode,
        (0, T[-1]),
        np.zeros(m.n_states),
        t_eval=T,
        args=(continuize_order_zero(np.array(infu_time), np.array(infu_rate)),),
        method="LSODA",
        rtol=1e-10,
        atol=1e-12,
        max_step=0.5,
    )
    np.testing.assert_allclose(pred.cp, sol.y[0] / m.pk.V1, rtol=1e-5, atol=1e-9)
    assert pred.ce is not None
    np.testing.assert_allclose(pred.ce, sol.y[-1], rtol=1e-5, atol=1e-9)


def test_omega_depends_on_sex_and_endpoint():
    def cv(m, name):
        return 100 * np.sqrt(np.exp(m.omega.variances[name]) - 1)

    assert cv(Model(MALE), "AC50") == pytest.approx(23)
    assert cv(Model(FEMALE), "AC50") == pytest.approx(70)
    assert cv(Model(FEMALE, endpoint="threshold"), "AC50") == pytest.approx(49)
    assert cv(Model(endpoint="threshold"), "ke0") == pytest.approx(45)
    assert cv(Model(), "ke0") == pytest.approx(55)
    assert cv(Model(), "k21") == pytest.approx(20)
    assert Model.omega is None  # set per instance


def test_with_eta_on_micro_constants():
    m = Model()
    e = 0.2
    ind = m.with_eta({"k10": e})
    assert ind.pk.CL == pytest.approx(m.pk.CL * np.exp(e))
    assert ind.pk.V1 == m.pk.V1 and ind.pk.Q2 == m.pk.Q2 and ind.pk.V2 == m.pk.V2
    ind = m.with_eta({"k21": e, "AC50": -e, "ke0": e})
    assert ind.pk.k21 == pytest.approx(m.pk.k21 * np.exp(e))
    assert ind.pk.k12 == pytest.approx(m.pk.k12)
    assert ind.parameters.AC50 == pytest.approx(m.parameters.AC50 * np.exp(-e))
    assert ind.pk.ke0 == pytest.approx(m.pk.ke0 * np.exp(e))
    # The typical model is unchanged
    assert m.pk == Model().pk and m.parameters == Model().parameters


def test_sample():
    rng = np.random.default_rng(1)
    for _ in range(20):
        ind = Model(FEMALE).sample(rng)
        values = [*ind.pk, *ind.parameters]
        assert all(np.isfinite(v) and v > 0 for v in values)
        pred = ind.simulate(*study_regimen(70), [0.0, 60.0, 240.0])
        assert pred.effect is not None and np.all(np.isfinite(pred.effect))


def test_invalid_options_and_ranges():
    with pytest.raises(ValueError, match="endpoint"):
        Model(endpoint="pain")
    with pytest.raises(ValueError, match="sex"):
        Model({"sex": "x"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Model()
        Model(FEMALE, endpoint="threshold")
    with pytest.warns(UserWarning, match="age"):
        Model({"age": 70})
    with pytest.warns(UserWarning, match="weight"):
        Model({"weight": 120})
