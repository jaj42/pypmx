"""Sarton morphine PK/PD model (analgesia to transcutaneous electrical stimulation)."""

from __future__ import annotations

from collections.abc import Mapping
from math import pi, sqrt
from typing import Any, ClassVar, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from pypmx.iiv import Omega
from pypmx.pk import Covariates, FloatArray, LinearPKModel, PKParameters, Units

MORPHINE_MW = 285.34  # g/mol: 1 nmol/L = 0.28534 ng/ml
NM_TO_NG_ML = MORPHINE_MW / 1000

# Web supplement, Appendix 3: V1 (L/kg), micro rate constants (min^-1), %CV
SARTON_PK = {"V1": 0.075, "k10": 0.300, "k12": 0.183, "k21": 0.087,
             "k13": 0.290, "k31": 0.013}  # fmt: skip
SARTON_PK_CV = {"V1": 13, "k10": 12, "k12": 11, "k21": 20, "k13": 14, "k31": 18}

# Table 3. Values shared by both sexes, then (ke0 min^-1, AC50 nM) per sex.
# "cv" holds the interindividual %CV.
SARTON_PD: dict[str, dict[str, Any]] = {
    "threshold": {
        "baseline": 21.4, "gamma": 2.6, "sigma": 0.095,
        "m": {"ke0": 0.0070, "AC50": 71.2},
        "f": {"ke0": 0.0030, "AC50": 41.7},
        "cv": {"ke0": 45, "baseline": 28, "gamma": 48, "sigma": 36,
               "AC50": {"m": 32, "f": 49}},
    },
    "tolerance": {
        "baseline": 39.1, "gamma": 2.8, "sigma": 0.079,
        "m": {"ke0": 0.0073, "AC50": 76.5},
        "f": {"ke0": 0.0024, "AC50": 32.9},
        "cv": {"ke0": 55, "baseline": 25, "gamma": 50, "sigma": 28,
               "AC50": {"m": 23, "f": 70}},
    },
}  # fmt: skip

_MICRO = ("k10", "k12", "k21", "k13", "k31")


class Sarton(LinearPKModel):
    """3 compartment morphine PK model with an analgesia PD (sex specific)

    Units:
    weight (kg), time (min), volumes (L), clearances (L/min), doses (ug),
    concentrations (ng/ml = ug/L, arterial plasma), effect (mA).
    The paper reports concentrations in nM; AC50 is converted with the
    morphine molar mass 285.34 g/mol (``MORPHINE_MW``, 1 nM = 0.28534 ng/ml).

    Reference:
    Sarton E, Olofsen E, Romberg R, den Hartigh J, Kest B, Nieuwenhuijs D,
    Burm A, Teppema L, Dahan A. Sex differences in morphine analgesia: an
    experimental study in healthy volunteers. Anesthesiology.
    2000;93(5):1245-54. doi:10.1097/00000542-200011000-00018.

    PK (web supplement, Appendix 3): V1 = 0.075 L/kg, k10 0.300,
    k12 0.183, k21 0.087, k13 0.290, k31 0.013 min^-1. No covariate (sex,
    age, weight, LBM) was significant. Peripheral volumes and clearances are
    derived from the rate constants (``PKParameters.from_micro``).

    PD (Table 3), constructor option ``endpoint``: "tolerance" (default) or
    "threshold". Effect-site equilibration ``ke0`` and potency ``AC50`` depend
    on sex; ``baseline``, ``gamma`` and ``sigma`` do not. ``pd(ce)`` returns
    the median stimulus current (mA) at which the response (pain threshold or
    tolerance) occurs:

        current = baseline * (1 + (Ce / AC50) ** gamma)

    The intra-individual variability of the response current is log-logistic
    with median ``pd(ce)``; ``sigma`` is the SD of the underlying logistic of
    ln(current), see :meth:`response_probability`.

    IIV (``omega``, log-normal, depends on sex and endpoint): %CV on V1 and the
    micro rate constants (Appendix 3) and on ke0, AC50, baseline, gamma and
    sigma (Table 3). The rate constants are the parameters with random
    effects, so an eta on ``k10`` changes CL only.

    Assumptions:
    - The supplement (eq. 6) writes ``baseline * (1 + Ce/AC50) ** gamma``; the
      main text (eqs. 1 and 3) and the statement that the current is twice
      the baseline when Ce = AC50 (Results, Fig. 6) give the form above,
      which is used.
    - The PK was fitted to data from a study not designed for PK analysis
      (bolus 100 ug/kg, then 30 ug/kg/h for 1 h, sampling up to 7 h). The PD
      was fitted with fixed individual PK (two-stage). M3G and M6G are not
      modelled.

    Population: 20 healthy volunteers (10 M / 10 F), age 21-36 y, weight
    75.9 +/- 2.4 kg (M) and 64.8 +/- 1.9 kg (F) (mean +/- SEM, Table 1).
    Weight ranges are not reported: a warning is issued outside 21-36 y and
    outside approximately 50-95 kg (mean +/- 2 SD of each sex).
    """

    units: ClassVar[Units] = Units(time="min", cp="ng/ml", effect="mA")
    covariate_ranges: ClassVar[dict[str, tuple[float, float]]] = {
        "age": (21, 36),
        "weight": (50, 95),  # approximate
    }
    options: ClassVar[tuple[str, ...]] = ("endpoint",)
    endpoints = tuple(SARTON_PD)

    class Parameters(NamedTuple):
        AC50: float  # ng/ml
        baseline: float  # mA
        gamma: float
        sigma: float  # SD of the logistic of ln(current)

    parameters: Parameters
    omega: Omega  # instance level: depends on sex and endpoint

    def __init__(
        self,
        covars: Mapping[str, Any] | None = None,
        endpoint: str = "tolerance",
    ):
        if endpoint not in SARTON_PD:
            raise ValueError(
                f"Unknown endpoint {endpoint!r}, expected one of {self.endpoints}"
            )
        self.endpoint = endpoint
        c = self._set_covariates(covars, Covariates)
        if c.sex not in ("m", "f"):
            raise ValueError(f"Unknown sex {c.sex!r}, expected 'm' or 'f'")
        pd = SARTON_PD[endpoint]
        by_sex = pd[c.sex]

        k = SARTON_PK
        self.pk = PKParameters.from_micro(
            V1=k["V1"] * c.weight,
            **{name: k[name] for name in _MICRO},
            ke0=by_sex["ke0"],
        )
        self.parameters = self.Parameters(
            AC50=by_sex["AC50"] * NM_TO_NG_ML,
            baseline=pd["baseline"],
            gamma=pd["gamma"],
            sigma=pd["sigma"],
        )
        cv = pd["cv"]
        self.omega = Omega.from_cv(
            {
                **SARTON_PK_CV,
                "ke0": cv["ke0"],
                "AC50": cv["AC50"][c.sex],
                "baseline": cv["baseline"],
                "gamma": cv["gamma"],
                "sigma": cv["sigma"],
            }
        )

    def pd(self, ce: ArrayLike) -> FloatArray:
        """Median current (mA) at which the response occurs, for Ce (ng/ml)."""
        p = self.parameters
        x = np.clip(np.asarray(ce, dtype=float), 0.0, None) / p.AC50
        return p.baseline * (1.0 + x**p.gamma)

    def response_probability(self, current: ArrayLike, ce: ArrayLike) -> FloatArray:
        """Probability that the response occurs at or below ``current`` (mA).

        Log-logistic CDF with median ``pd(ce)`` and logistic scale
        ``sigma * sqrt(3) / pi`` on ln(current) (Fig. 1 and web supplement,
        eq. 4).
        """
        scale = self.parameters.sigma * sqrt(3) / pi
        z = (np.log(np.asarray(current, dtype=float)) - np.log(self.pd(ce))) / scale
        return 1.0 / (1.0 + np.exp(-z))

    # ---- IIV: random effects on the micro rate constants ------------------

    def _get_values(self, names: tuple[str, ...]) -> dict[str, float]:
        return {
            n: getattr(self.pk if n in _MICRO or n in PKParameters._fields
                       else self.parameters, n)
            for n in names
        }  # fmt: skip

    def _set_values(self, values: Mapping[str, float]) -> None:
        pk = self.pk
        micro = {n: values.get(n, getattr(pk, n)) for n in _MICRO}
        self.pk = PKParameters.from_micro(
            V1=values.get("V1", pk.V1), **micro, ke0=values.get("ke0", pk.ke0)
        )
        other = {k: v for k, v in values.items() if k in self.Parameters._fields}
        self.parameters = self.parameters._replace(**other)
