"""Pure mortality curves: SSA 2023 Period Life Table, SOA 2012 IAM Basic, and health scaling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Sex = Literal["male", "female", "unisex"]
MortalityBasis = Literal["general_pop", "annuitant"]

MIN_TABLE_AGE = 40
MAX_PURCHASE_AGE = 80
TERMINAL_AGE = 115
MIN_HEALTH_MULT = 0.25
MAX_HEALTH_MULT = 3.50
HALF = 0.5
AGE_85 = 85
AGE_90 = 90
AGE_95 = 95

MORTALITY_SOURCE_LABEL = "SSA 2023 Period Life Table (2026 TR) & SOA 2012 IAM Basic (IDs 2581/2582)"
ANCHOR_AGES: tuple[int, ...] = (40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115)

# Verified SSA 2023 Period Life Table (2026 Trustees Report) single-year death probabilities q_x
SSA_MALE_QX_ANCHORS: tuple[float, ...] = (
    0.003115,
    0.003931,
    0.005126,
    0.007491,
    0.011337,
    0.016455,
    0.022903,
    0.033802,
    0.055633,
    0.092680,
    0.159458,
    0.262268,
    0.366568,
    0.467998,
    0.597297,
    0.762319,
)
SSA_FEMALE_QX_ANCHORS: tuple[float, ...] = (
    0.001643,
    0.002187,
    0.003030,
    0.004532,
    0.006923,
    0.010188,
    0.014769,
    0.023846,
    0.041183,
    0.071752,
    0.129176,
    0.216846,
    0.329680,
    0.451031,
    0.597297,
    0.762319,
)

# Verified SOA 2012 IAM Basic (unloaded voluntary annuitant experience, Table IDs 2581/2582) q_x
IAM_2012_BASIC_MALE_QX_ANCHORS: tuple[float, ...] = (
    0.000955,
    0.001355,
    0.002285,
    0.003616,
    0.005662,
    0.009007,
    0.012619,
    0.020905,
    0.036927,
    0.066505,
    0.122214,
    0.205844,
    0.298452,
    0.400000,
    0.400000,
    0.400000,
)
IAM_2012_BASIC_FEMALE_QX_ANCHORS: tuple[float, ...] = (
    0.000613,
    0.000866,
    0.001290,
    0.002166,
    0.003844,
    0.006829,
    0.010083,
    0.015869,
    0.027579,
    0.054441,
    0.098197,
    0.162722,
    0.256357,
    0.367898,
    0.400000,
    0.400000,
)


@dataclass(frozen=True)
class MortalityTableAnchors:
    """Compact 5-year anchor table exported to JSON so TypeScript mirrors Python mortality identically."""

    source_label: str
    terminal_age: int
    anchor_ages: tuple[int, ...]
    male_qx: tuple[float, ...]
    female_qx: tuple[float, ...]
    annuitant_male_qx: tuple[float, ...]
    annuitant_female_qx: tuple[float, ...]


DEFAULT_MORTALITY_ANCHORS = MortalityTableAnchors(
    source_label=MORTALITY_SOURCE_LABEL,
    terminal_age=TERMINAL_AGE,
    anchor_ages=ANCHOR_AGES,
    male_qx=SSA_MALE_QX_ANCHORS,
    female_qx=SSA_FEMALE_QX_ANCHORS,
    annuitant_male_qx=IAM_2012_BASIC_MALE_QX_ANCHORS,
    annuitant_female_qx=IAM_2012_BASIC_FEMALE_QX_ANCHORS,
)


@dataclass(frozen=True)
class SurvivalCurve:
    """Complete discrete survival distribution from `purchase_age` through `terminal_age`."""

    purchase_age: int
    sex: Sex
    basis: MortalityBasis
    health_multiplier: float
    ages: tuple[int, ...]
    qx: tuple[float, ...]
    survival: tuple[float, ...]
    mid_year_survival: tuple[float, ...]
    death_probs: tuple[float, ...]
    life_expectancy: float
    prob_survive_85: float
    prob_survive_90: float
    prob_survive_95: float
    median_remaining_years: float


def _log_linear_interp(age: int, xs: tuple[int, ...], ys: tuple[float, ...]) -> float:
    """Piecewise log-linear (local Gompertz) interpolation across 5-year mortality anchors."""
    if age <= xs[0]:
        return ys[0]
    if age >= xs[-1]:
        return ys[-1]
    for idx in range(len(xs) - 1):
        x0, x1 = xs[idx], xs[idx + 1]
        if x0 <= age <= x1:
            if age == x0:
                return ys[idx]
            if age == x1:
                return ys[idx + 1]
            weight = (age - x0) / float(x1 - x0)
            return math.exp((1.0 - weight) * math.log(ys[idx]) + weight * math.log(ys[idx + 1]))
    return ys[-1]


def _apply_hazard_multiplier(qx: float, multiplier: float) -> float:
    """Apply exact proportional-hazard scaling p' = (1 - q)^m => q' = 1 - (1 - q)^m."""
    if qx >= 1.0:
        return 1.0
    if qx <= 0.0:
        return 0.0
    if multiplier == 1.0:
        return qx
    return float(1.0 - ((1.0 - qx) ** multiplier))


def annual_qx_at_age(
    age: int,
    sex: Sex,
    *,
    basis: MortalityBasis = "general_pop",
    health_multiplier: float = 1.0,
    anchors: MortalityTableAnchors = DEFAULT_MORTALITY_ANCHORS,
) -> float:
    """Return single-year mortality probability q_x at integer age."""
    if age < MIN_TABLE_AGE or age > anchors.terminal_age:
        raise ValueError(f"age must be in [{MIN_TABLE_AGE}, {anchors.terminal_age}], got {age}")
    if not (math.isfinite(health_multiplier) and MIN_HEALTH_MULT <= health_multiplier <= MAX_HEALTH_MULT):
        raise ValueError(
            f"health_multiplier must be finite and in [{MIN_HEALTH_MULT}, {MAX_HEALTH_MULT}], "
            f"got {health_multiplier}"
        )

    male_table = anchors.annuitant_male_qx if basis == "annuitant" else anchors.male_qx
    female_table = anchors.annuitant_female_qx if basis == "annuitant" else anchors.female_qx

    if sex == "male":
        q_base = _log_linear_interp(age, anchors.anchor_ages, male_table)
    elif sex == "female":
        q_base = _log_linear_interp(age, anchors.anchor_ages, female_table)
    else:
        q_m = _log_linear_interp(age, anchors.anchor_ages, male_table)
        q_f = _log_linear_interp(age, anchors.anchor_ages, female_table)
        q_base = HALF * (q_m + q_f)

    return _apply_hazard_multiplier(q_base, health_multiplier)


def survival_prob_at_age(curve: SurvivalCurve, target_age: int) -> float:
    """Return survival probability S(target_age - purchase_age), clamped to [0, 1]."""
    offset = target_age - curve.purchase_age
    if offset <= 0:
        return 1.0
    if offset >= len(curve.survival):
        return 0.0
    return curve.survival[offset]


def _compute_median_remaining_years(survival: list[float]) -> float:
    """Linearly interpolate the exact remaining lifetime t where S(t) crosses 0.50."""
    for idx in range(len(survival) - 1):
        s0, s1 = survival[idx], survival[idx + 1]
        if s0 >= HALF >= s1:
            span = s0 - s1
            if span <= 0.0:
                return float(idx)
            return idx + (s0 - HALF) / span
    return float(len(survival) - 1)


def survival_curve(
    purchase_age: int,
    sex: Sex,
    *,
    basis: MortalityBasis = "general_pop",
    health_multiplier: float = 1.0,
    anchors: MortalityTableAnchors = DEFAULT_MORTALITY_ANCHORS,
) -> SurvivalCurve:
    """Build the complete discrete survival table from `purchase_age` through `terminal_age`."""
    if not (MIN_TABLE_AGE <= purchase_age <= MAX_PURCHASE_AGE):
        raise ValueError(f"purchase_age must be in [{MIN_TABLE_AGE}, {MAX_PURCHASE_AGE}], got {purchase_age}")

    qx_list: list[float] = []
    surv: list[float] = [1.0]
    ages: list[int] = [purchase_age]
    for age in range(purchase_age, anchors.terminal_age + 1):
        q = annual_qx_at_age(
            age,
            sex,
            basis=basis,
            health_multiplier=health_multiplier,
            anchors=anchors,
        )
        qx_list.append(q)
        next_s = 0.0 if age == anchors.terminal_age else surv[-1] * (1.0 - q)
        surv.append(next_s)
        ages.append(age + 1)

    mid_surv = [HALF * (surv[i] + surv[i + 1]) for i in range(len(qx_list))]
    deaths = [surv[i] - surv[i + 1] for i in range(len(qx_list))]
    # Complete life expectancy under uniform distribution of deaths: sum_{t>=1} S(t) + 0.5
    life_exp = sum(surv[1:]) + HALF

    def _prob_at(target_age: int) -> float:
        offset = target_age - purchase_age
        if offset <= 0:
            return 1.0
        if offset >= len(surv):
            return 0.0
        return surv[offset]

    return SurvivalCurve(
        purchase_age=purchase_age,
        sex=sex,
        basis=basis,
        health_multiplier=health_multiplier,
        ages=tuple(ages),
        qx=tuple(qx_list),
        survival=tuple(surv),
        mid_year_survival=tuple(mid_surv),
        death_probs=tuple(deaths),
        life_expectancy=life_exp,
        prob_survive_85=_prob_at(AGE_85),
        prob_survive_90=_prob_at(AGE_90),
        prob_survive_95=_prob_at(AGE_95),
        median_remaining_years=_compute_median_remaining_years(surv),
    )
