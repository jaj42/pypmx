"""Noradrenaline (norepinephrine) models.

- :class:`Joachim` (also exported as ``Noradrenaline``): 2-compartment PK
  with endogenous production, an infusion lag and an effect site driving mean
  arterial pressure through a sigmoid Emax model.
- :class:`Li`: 2-compartment PK with endogenous production and a lag, in
  healthy volunteers awake and under propofol/remifentanil anaesthesia
  (Li et al. Clin Pharmacokinet 2024). PK only.

Both models share :class:`EndogenousNoradrenaline`: the endogenous production
``EPROD`` enters the central compartment, a simulation starts at the
endogenous steady state ``Cp = EPROD/CL``, and ``amount_unit`` sets the unit
of amounts.

Units: weight (kg), time (min), volumes (L), clearances (L/min), MAP (mmHg).
Amounts are in nmol by default (rates in nmol/min, concentrations in nmol/L).
With ``amount_unit="ug"`` amounts are in µg of noradrenaline tartrate, the
commercial salt (rates in µg/min, concentrations in µg/L): bitartrate
monohydrate, 337.28 g/mol, so 1 µg = 2.965 nmol and 5 µg/h is 0.2471 nmol/min.
This matches the French labelling (e.g. Tanoren SmPC): 1 mg of tartrate is
equivalent to 0.5 mg of base.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from math import exp
from typing import Any, ClassVar, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from pypmx.iiv import Omega
from pypmx.pk import FloatArray, LinearPKModel, PKParameters, Units

# Bitartrate monohydrate (C8H11NO3·C4H6O6·H2O): 1 µg of tartrate = 2.965 nmol
MW_NORADRENALINE_TARTRATE = 337.28  # g/mol

# Factor from nmol to each amount unit
AMOUNT_UNITS = {"nmol": 1.0, "ug": MW_NORADRENALINE_TARTRATE / 1000}


class EndogenousNoradrenaline(LinearPKModel):
    """Common base of the noradrenaline models.

    Subclasses call :meth:`_set_amount_unit` first in ``__init__``, multiply
    every amount-valued parameter (``EPROD``, and concentrations such as
    ``EC50``) by the factor it returns, and set ``parameters`` with an
    ``EPROD`` field (amount/min).
    """

    # Default (nmol); each instance sets its own from amount_unit.
    units: ClassVar[Units] = Units(time="min", cp="nmol/l")
    options: ClassVar[tuple[str, ...]] = ("amount_unit",)

    amount_unit: str
    parameters: Any

    def _set_amount_unit(self, amount_unit: str) -> float:
        """Set ``amount_unit`` and ``units``; return the factor from nmol."""
        try:
            factor = AMOUNT_UNITS[amount_unit]
        except KeyError:
            raise ValueError(
                f"amount_unit must be one of {list(AMOUNT_UNITS)}, not {amount_unit!r}"
            ) from None
        self.amount_unit = amount_unit
        # LinearPKModel.units is a ClassVar: an instance attribute shadows it.
        vars(self)["units"] = type(self).units._replace(cp=f"{amount_unit}/l")
        return factor

    @property
    def forcing(self) -> FloatArray:
        f = np.zeros(self.n_states)
        f[0] = self.parameters.EPROD
        return f

    def with_parameters(self, **kw: float):
        """Copy with some ``pk`` and/or ``parameters`` fields replaced."""
        pk_kw = {k: v for k, v in kw.items() if k in PKParameters._fields}
        other = {k: v for k, v in kw.items() if k not in pk_kw}
        new = copy.copy(self)
        new.pk = self.pk._replace(**pk_kw)
        new.parameters = self.parameters._replace(**other)
        return new


class JoachimCovariates(NamedTuple):
    weight: float = 70  # kg, total body weight


class Joachim(EndogenousNoradrenaline):
    """Joachim noradrenaline PK/PD model (2 compartments, effect site, MAP)

    - ``A1' = r(t - lag) + EPROD - (k10 + k12)·A1 + k21·A2`` with
      ``lag = PKLAG + PDLAG``; the state starts at the endogenous steady
      state ``Cp = EPROD/CL`` (0.913 nmol/L typical).
    - V1 1.08 L, V2 1.39 L, CL 1.49 L/min, Q 0.319 L/min, EPROD
      1.36 nmol/min, ke0 1.29 /min, lag 0.546 - 0.188 min.
    - Allometric scaling on ``weight`` (reference 70 kg): volumes ^1,
      CL/Q/EPROD ^0.75, ke0 ^0.25.
    - ``MAP = E0 + EMAX·Ce^GAMMA/(EC50^GAMMA + Ce^GAMMA)`` with E0 55.8 mmHg,
      EMAX 200 mmHg, EC50 54.2 nmol/L, GAMMA 1.34.

    No IIV and no covariate ranges.

    ``amount_unit`` (``"nmol"``, default, or ``"ug"`` of tartrate) sets the
    amount unit: EPROD and EC50 are converted, so MAP does not depend on it.
    """

    units: ClassVar[Units] = Units(time="min", cp="nmol/l", effect="MAP (mmHg)")

    class Thetas(NamedTuple):
        """Typical values for a 70 kg patient (amounts in nmol)."""

        V1: float = 1.08
        V2: float = 1.39
        CL: float = 1.49
        Q: float = 0.319
        EPROD: float = 1.36  # nmol/min
        KE0: float = 1.29
        PKLAG: float = 0.546  # min
        PDLAG: float = -0.188  # min
        E0: float = 55.8
        EC50: float = 54.2  # nmol/L
        EMAX: float = 200
        GAMMA: float = 1.34
        weight_ref: float = 70

    class Parameters(NamedTuple):
        """Individual non-PK parameters (EPROD is weight-scaled)."""

        EPROD: float
        PKLAG: float
        PDLAG: float
        E0: float
        EC50: float
        EMAX: float
        GAMMA: float

    thetas: ClassVar[Thetas] = Thetas()
    parameters: Parameters

    def __init__(
        self, covars: Mapping[str, Any] | None = None, amount_unit: str = "nmol"
    ):
        unit = self._set_amount_unit(amount_unit)
        c = self._set_covariates(covars, JoachimCovariates)
        th = self.thetas

        def scale(exponent: float) -> float:
            return (c.weight / th.weight_ref) ** exponent

        self.pk = PKParameters(
            V1=th.V1 * scale(1),
            V2=th.V2 * scale(1),
            CL=th.CL * scale(0.75),
            Q2=th.Q * scale(0.75),
            ke0=th.KE0 * scale(0.25),
        )
        self.parameters = self.Parameters(
            EPROD=th.EPROD * scale(0.75) * unit,
            PKLAG=th.PKLAG,
            PDLAG=th.PDLAG,
            E0=th.E0,
            EC50=th.EC50 * unit,
            EMAX=th.EMAX,
            GAMMA=th.GAMMA,
        )

    @property
    def lag(self) -> float:
        return self.parameters.PKLAG + self.parameters.PDLAG

    def pd(self, ce: ArrayLike, E0: float | None = None) -> FloatArray:
        """MAP (mmHg) from Ce: sigmoid Emax on top of ``E0``."""
        p = self.parameters
        e0 = p.E0 if E0 is None else E0
        ce_g = np.asarray(ce, dtype=float) ** p.GAMMA
        return e0 + p.EMAX * ce_g / (p.EC50**p.GAMMA + ce_g)


Noradrenaline = Joachim  # historical name


class LiCovariates(NamedTuple):
    weight: float = 70  # kg, total body weight
    age: float = 35  # years
    cp_propofol: float = 0.0  # measured propofol plasma concentration, µg/mL


class Li(EndogenousNoradrenaline):
    """Li noradrenaline PK model (2 compartments, no effect site)

    Reference:
    Li Y, Koomen JV, Eleveld DJ, van den Berg JP, Vos JJ, de Keijzer IN,
    Struys MMRF, Colin PJ. Population Pharmacokinetic Modelling of
    Norepinephrine in Healthy Volunteers Prior to and During General
    Anesthesia. Clin Pharmacokinet. 2024;63:1597-1608.
    doi:10.1007/s40262-024-01430-y.

    36 healthy volunteers (18-70 y, 51.5-94.8 kg), step-up infusion of
    0.04-0.20 µg/kg/min awake, then under propofol/remifentanil TCI (Eleveld
    models). Arterial samples. Parameters from Table 3:

    - ``A1' = r(t - lag) + EPROD - (k10 + k12)·A1 + k21·A2``; the state
      starts at the endogenous steady state ``Cp = EPROD/CL`` (1.40 nmol/L
      typical).
    - V1 (Vc) 2.4 L, V2 (Vp) 3.6 L, CL 2.1 L/min, Q 0.6 L/min, EPROD
      497.7 ng/min (2.942 nmol/min, see ``Thetas.EPROD``), lag 13.7 s.
    - Allometric scaling on ``weight``: volumes ^1, CL/Q/EPROD ^0.75,
      lag ^0.25. The reference weight is not stated in the paper; 70 kg is
      assumed.
    - ``CL·exp(θAGE/100·(age - 35))·exp(θCPROP/100·cp_propofol)`` with
      θAGE = -0.344 and θCPROP = -3.57 (Eqs. 2 and 4). The /100 on θCPROP is
      inferred: it gives the reported 11.8 % lower CL at the median propofol
      concentration of 3.53 µg/mL (the awake baseline is 0 µg/mL).
    - In the paper the propofol concentration is a time-varying covariate;
      here ``cp_propofol`` is constant over a simulation (0 = awake).

    IIV (``omega``, log-normal, %CV): CL 10.6, V1 44.5, V2 40.4, EPROD 30.4.
    The IIV on the propofol effect (266 %CV, an eta on the θCPROP slope) and
    the residual error (16.7 % proportional, 32.4 additive) are not included.
    A warning is issued outside the studied weight and age ranges.

    ``amount_unit`` (``"nmol"``, default, or ``"ug"`` of tartrate) sets the
    amount unit: EPROD is converted.
    """

    covariate_ranges: ClassVar[dict[str, tuple[float, float]]] = {
        "weight": (51.5, 94.8),
        "age": (18, 70),
    }
    omega: ClassVar[Omega | None] = Omega.from_cv(
        {"CL": 10.6, "V1": 44.5, "V2": 40.4, "EPROD": 30.4}
    )

    class Thetas(NamedTuple):
        """Typical values for a 70 kg, 35 year old awake patient (nmol)."""

        V1: float = 2.4
        V2: float = 3.6
        CL: float = 2.1
        Q: float = 0.6
        # The paper gives PROD in ng/min of base (169.18 g/mol); with the
        # concentrations measured in nmol/L this reproduces the observed
        # baseline (2.942 / 2.1 = 1.40 nmol/L, Table 2).
        EPROD: float = 497.7 / 169.18  # nmol/min
        LAG: float = 13.7 / 60  # min
        AGE_CL: float = -0.344
        CPROP_CL: float = -3.57
        weight_ref: float = 70
        age_ref: float = 35

    class Parameters(NamedTuple):
        """Individual non-PK parameters (EPROD and LAG are weight-scaled)."""

        EPROD: float
        LAG: float

    thetas: ClassVar[Thetas] = Thetas()
    parameters: Parameters

    def __init__(
        self, covars: Mapping[str, Any] | None = None, amount_unit: str = "nmol"
    ):
        unit = self._set_amount_unit(amount_unit)
        c = self._set_covariates(covars, LiCovariates)
        th = self.thetas

        def scale(exponent: float) -> float:
            return (c.weight / th.weight_ref) ** exponent

        f_age = exp(th.AGE_CL / 100 * (c.age - th.age_ref))
        f_prop = exp(th.CPROP_CL / 100 * c.cp_propofol)
        self.pk = PKParameters(
            V1=th.V1 * scale(1),
            V2=th.V2 * scale(1),
            CL=th.CL * scale(0.75) * f_age * f_prop,
            Q2=th.Q * scale(0.75),
        )
        self.parameters = self.Parameters(
            EPROD=th.EPROD * scale(0.75) * unit,
            LAG=th.LAG * scale(0.25),
        )

    @property
    def lag(self) -> float:
        return self.parameters.LAG
