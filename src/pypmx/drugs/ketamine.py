"""Racemic ketamine models compared by Absalom et al. (2007).

All three are weight-scaled V1 with fixed micro rate constants, as tabulated
in Table 1 of:

Absalom AR, Lee M, Menon DK, Sharar SR, De Smet T, Halliday J, Ogden M,
Corlett P, Honey GD, Fletcher PC. Predictive performance of the Domino,
Hijazi, and Clements models during low-dose target-controlled ketamine
infusions in healthy volunteers. Br J Anaesth. 2007;98(5):615-23.
doi:10.1093/bja/aem063.

In that study (53 healthy volunteers, 55-102 kg, targets 50-200 ng/ml) the
Clements 250 model performed best (MDPE -1.8 %, MDAPE 23.7 %), Domino
underpredicted late concentrations, and Hijazi performed worst.

Common to all models:
- Units: weight (kg, total body weight), time (min), volumes (L),
  clearances (L/min), dose (ug), concentrations (ng/ml), venous plasma,
  racemic ketamine. Norketamine is not modelled.
- No effect site (ke0 = 0).
- No covariate ranges: the original papers do not report weight ranges, so
  no warning is issued.
"""

from collections.abc import Mapping
from typing import Any, ClassVar, NamedTuple

from pypmx.pk import LinearPKModel, PKParameters, Units


class Covariates(NamedTuple):
    weight: float = 70


def _per_kg(weight: float, v1_ml_kg: float, **k: float) -> PKParameters:
    return PKParameters.from_micro(V1=v1_ml_kg * weight / 1000, **k)


class Clements(LinearPKModel):
    """Clements ketamine model (2 compartments, no effect site)

    Reference:
    Clements JA, Nimmo WS. Pharmacokinetics and analgesic effect of ketamine
    in man. Br J Anaesth. 1981;53(1):27-30. doi:10.1093/bja/53.1.27.

    Five healthy male volunteers given a single i.v. bolus of 125 or
    250 ug/kg (constructor option ``bolus``); one parameter set per dose.
    Elimination half-life 186 min (abstract). Parameters from Absalom 2007
    Table 1 (see module docstring):

    - 125: V1 1245.5 ml/kg, k10 0.0131, k12 0.0219, k21 0.0132 /min
    - 250: V1 1752.2 ml/kg, k10 0.0109, k12 0.0186, k21 0.0137 /min
    """

    units: ClassVar[Units] = Units(time="min", cp="ng/ml")
    options: ClassVar[tuple[str, ...]] = ("bolus",)

    PARAMETERS: ClassVar[dict[int, dict[str, float]]] = {
        125: {"v1_ml_kg": 1245.5, "k10": 0.0131, "k12": 0.0219, "k21": 0.0132},
        250: {"v1_ml_kg": 1752.2, "k10": 0.0109, "k12": 0.0186, "k21": 0.0137},
    }

    def __init__(self, covars: Mapping[str, Any] | None = None, bolus: int = 250):
        if bolus not in self.PARAMETERS:
            raise ValueError(
                f"bolus must be one of {list(self.PARAMETERS)}, not {bolus!r}"
            )
        self.bolus = bolus
        c = self._set_covariates(covars, Covariates)
        self.pk = _per_kg(c.weight, **self.PARAMETERS[bolus])


class Domino(LinearPKModel):
    """Domino ketamine model (3 compartments, no effect site)

    Reference:
    Domino EF, Zsigmond EK, Domino LE, Domino KE, Kothary SP, Domino SE.
    Plasma levels of ketamine and two of its metabolites in surgical patients
    using a gas chromatographic mass fragmentographic assay. Anesth Analg.
    1982;61(2):87-92.

    Seven premedicated surgical patients, 2.0-2.2 mg/kg i.v. over 30 s.
    Commonly used for low-dose ketamine TCI. Parameters from Absalom 2007
    Table 1: V1 63.0 ml/kg, k10 0.4381, k12 0.5921, k13 0.5900,
    k21 0.2470, k31 0.0146 /min.
    """

    units: ClassVar[Units] = Units(time="min", cp="ng/ml")

    def __init__(self, covars: Mapping[str, Any] | None = None):
        c = self._set_covariates(covars, Covariates)
        self.pk = _per_kg(
            c.weight, v1_ml_kg=63.0,
            k10=0.4381, k12=0.5921, k13=0.5900, k21=0.2470, k31=0.0146,
        )  # fmt: skip


class Hijazi(LinearPKModel):
    """Hijazi ketamine model (2 compartments, no effect site)

    Reference:
    Hijazi Y, Bodonian C, Bolon M, Salord F, Boulieu R. Pharmacokinetics and
    haemodynamics of ketamine in intensive care patients with brain or spinal
    cord injury. Br J Anaesth. 2003;90(2):155-60. doi:10.1093/bja/aeg028.

    Twelve ICU patients, 2 mg/kg bolus then 2 mg/kg/h. Clearance
    36.0 ml/min/kg, elimination half-life 4.9 h (abstract). Parameters from
    Absalom 2007 Table 1: V1 1080.0 ml/kg, k10 0.0333, k12 0.0088,
    k21 0.0030 /min.
    """

    units: ClassVar[Units] = Units(time="min", cp="ng/ml")

    def __init__(self, covars: Mapping[str, Any] | None = None):
        c = self._set_covariates(covars, Covariates)
        self.pk = _per_kg(c.weight, v1_ml_kg=1080.0, k10=0.0333, k12=0.0088, k21=0.0030)
