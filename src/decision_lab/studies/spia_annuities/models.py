"""Pure actuarial SPIA pricing, Money's Worth Ratio decomposition, and matched TIPS bond ladder."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from decision_lab.studies.spia_annuities.mortality import (
    DEFAULT_MORTALITY_ANCHORS,
    MAX_HEALTH_MULT,
    MAX_PURCHASE_AGE,
    MIN_HEALTH_MULT,
    MIN_TABLE_AGE,
    MortalityTableAnchors,
    Sex,
    SurvivalCurve,
    survival_curve,
    survival_prob_at_age,
)

ColaMode = Literal["real_cpi", "nominal", "fixed_3pct"]

FIXED_COLA_3PCT = 0.03
MIN_WEALTH = 100_000.0
MAX_WEALTH = 10_000_000.0
MIN_TARGET_SPENDING = 25_000.0
MAX_TARGET_SPENDING = 300_000.0
MAX_SS_ANNUAL_REAL = 100_000.0
MIN_SS_START_AGE = 62
MAX_SS_START_AGE = 70
MIN_REAL_RATE = -0.01
MAX_REAL_RATE = 0.08
MIN_INFLATION = 0.0
MAX_INFLATION = 0.10
MAX_INSURER_LOAD = 0.20
MAX_PERIOD_CERTAIN = 20
MIN_RISK_AVERSION = 0.0
MAX_RISK_AVERSION = 8.0
MAX_BEQUEST_STRENGTH = 6.0
MAX_LTC_SHOCK_PROB = 0.80
MAX_LTC_SHOCK_COST = 500_000.0
MIN_PLANNING_AGE = 80
MAX_PLANNING_AGE = 110
HALF_YEAR = 0.5
UNIT_PREMIUM = 100_000.0


@dataclass(frozen=True)
class SpiaParams:
    """Complete parameter specification for an individual SPIA pricing & lifecycle decision."""

    purchase_age: int = 65
    sex: Sex = "unisex"
    wealth: float = 500_000.0
    target_annual_spending: float = 52_000.0
    ss_annual_real: float = 28_000.0
    ss_start_age: int = 65
    real_rate: float = 0.02
    inflation_rate: float = 0.0225
    insurer_load: float = 0.05
    cola_mode: ColaMode = "real_cpi"
    period_certain_years: int = 0
    health_multiplier: float = 1.0
    risk_aversion: float = 3.0
    bequest_strength: float = 0.0
    ltc_shock_prob: float = 0.56
    ltc_shock_cost: float = 125_000.0
    planning_age: int = 95

    def __post_init__(self) -> None:
        self._validate_demographics()
        self._validate_rates_and_preferences()

    def _validate_demographics(self) -> None:
        if not (MIN_TABLE_AGE <= self.purchase_age <= MAX_PURCHASE_AGE):
            raise ValueError(f"purchase_age must be in [{MIN_TABLE_AGE}, {MAX_PURCHASE_AGE}]")
        if not (math.isfinite(self.wealth) and MIN_WEALTH <= self.wealth <= MAX_WEALTH):
            raise ValueError(f"wealth must be in [{MIN_WEALTH}, {MAX_WEALTH}], got {self.wealth}")
        if not (
            math.isfinite(self.target_annual_spending)
            and MIN_TARGET_SPENDING <= self.target_annual_spending <= MAX_TARGET_SPENDING
        ):
            raise ValueError(
                f"target_annual_spending must be in [{MIN_TARGET_SPENDING}, {MAX_TARGET_SPENDING}], "
                f"got {self.target_annual_spending}"
            )
        if not (math.isfinite(self.ss_annual_real) and 0.0 <= self.ss_annual_real <= MAX_SS_ANNUAL_REAL):
            raise ValueError(f"ss_annual_real must be in [0, {MAX_SS_ANNUAL_REAL}], got {self.ss_annual_real}")
        if not (MIN_SS_START_AGE <= self.ss_start_age <= MAX_SS_START_AGE):
            raise ValueError(f"ss_start_age must be in [{MIN_SS_START_AGE}, {MAX_SS_START_AGE}]")
        if not (
            math.isfinite(self.health_multiplier) and MIN_HEALTH_MULT <= self.health_multiplier <= MAX_HEALTH_MULT
        ):
            raise ValueError(
                f"health_multiplier must be in [{MIN_HEALTH_MULT}, {MAX_HEALTH_MULT}], "
                f"got {self.health_multiplier}"
            )
        if (
            not (MIN_PLANNING_AGE <= self.planning_age <= MAX_PLANNING_AGE)
            or self.planning_age <= self.purchase_age
        ):
            raise ValueError(
                f"planning_age must exceed purchase_age and lie in [{MIN_PLANNING_AGE}, {MAX_PLANNING_AGE}]"
            )

    def _validate_rates_and_preferences(self) -> None:
        if not (math.isfinite(self.real_rate) and MIN_REAL_RATE <= self.real_rate <= MAX_REAL_RATE):
            raise ValueError(f"real_rate must be in [{MIN_REAL_RATE}, {MAX_REAL_RATE}], got {self.real_rate}")
        if not (math.isfinite(self.inflation_rate) and MIN_INFLATION <= self.inflation_rate <= MAX_INFLATION):
            raise ValueError(
                f"inflation_rate must be in [{MIN_INFLATION}, {MAX_INFLATION}], got {self.inflation_rate}"
            )
        if not (math.isfinite(self.insurer_load) and 0.0 <= self.insurer_load <= MAX_INSURER_LOAD):
            raise ValueError(f"insurer_load must be in [0, {MAX_INSURER_LOAD}], got {self.insurer_load}")
        if not (0 <= self.period_certain_years <= MAX_PERIOD_CERTAIN):
            raise ValueError(f"period_certain_years must be in [0, {MAX_PERIOD_CERTAIN}]")
        if not (
            math.isfinite(self.risk_aversion) and MIN_RISK_AVERSION <= self.risk_aversion <= MAX_RISK_AVERSION
        ):
            raise ValueError(f"risk_aversion must be in [{MIN_RISK_AVERSION}, {MAX_RISK_AVERSION}]")
        if not (math.isfinite(self.bequest_strength) and 0.0 <= self.bequest_strength <= MAX_BEQUEST_STRENGTH):
            raise ValueError(f"bequest_strength must be in [0, {MAX_BEQUEST_STRENGTH}]")
        if not (math.isfinite(self.ltc_shock_prob) and 0.0 <= self.ltc_shock_prob <= MAX_LTC_SHOCK_PROB):
            raise ValueError(f"ltc_shock_prob must be in [0, {MAX_LTC_SHOCK_PROB}], got {self.ltc_shock_prob}")
        if not (math.isfinite(self.ltc_shock_cost) and 0.0 <= self.ltc_shock_cost <= MAX_LTC_SHOCK_COST):
            raise ValueError(f"ltc_shock_cost must be in [0, {MAX_LTC_SHOCK_COST}], got {self.ltc_shock_cost}")


def ss_flow_schedule(
    *,
    purchase_age: int,
    ss_start_age: int,
    ss_annual_real: float,
    n_years: int,
) -> tuple[float, ...]:
    """Return real Social Security benefit schedule: 0 before `ss_start_age`, then `ss_annual_real`."""
    return tuple(ss_annual_real if (purchase_age + t) >= ss_start_age else 0.0 for t in range(n_years))


@dataclass(frozen=True)
class SpiaPricingResult:
    """Exact SPIA pricing, Money's Worth Ratio decomposition, mortality credit, and breakeven ages."""

    fair_payout_rate_general_pop: float
    fair_payout_rate_annuitant: float
    market_payout_rate: float
    annual_initial_income_per_100k: float
    tips_ladder_payout_rate: float
    mortality_credit_rate_boost: float
    mortality_credit_annual_dollars: float
    mwr_actuarially_fair: float
    mwr_annuitant: float
    mwr_general_pop: float
    mwr_buyer: float
    load_wedge: float
    adverse_selection_wedge: float
    health_selection_edge: float
    breakeven_real_age: float
    breakeven_pv_age: float
    prob_beat_breakeven_pv: float
    life_expectancy_buyer: float
    life_expectancy_general_pop: float
    life_expectancy_annuitant: float
    prob_survive_85: float
    prob_survive_90: float
    prob_survive_95: float


def effective_cola_rate(cola_mode: ColaMode, inflation_rate: float) -> float:
    """Return the contractual annual nominal growth rate of SPIA payments."""
    if cola_mode == "real_cpi":
        return inflation_rate
    if cola_mode == "fixed_3pct":
        return FIXED_COLA_3PCT
    return 0.0


def real_payout_path_per_dollar(
    *,
    n_years: int,
    market_payout_rate: float,
    cola_mode: ColaMode,
    inflation_rate: float,
) -> tuple[float, ...]:
    """Return real annual SPIA income per $1 of premium for year offsets t = 0 .. n_years-1."""
    cola = effective_cola_rate(cola_mode, inflation_rate)
    real_growth = (1.0 + cola) / (1.0 + inflation_rate)
    return tuple(market_payout_rate * (real_growth**t) for t in range(n_years))


def annuity_pv_factor(
    curve: SurvivalCurve,
    *,
    real_rate: float,
    inflation_rate: float,
    cola_mode: ColaMode,
    period_certain_years: int = 0,
) -> float:
    """Exact monthly-equivalent (mid-year) actuarial present value per $1 of initial annual payout."""
    cola = effective_cola_rate(cola_mode, inflation_rate)
    real_growth = (1.0 + cola) / (1.0 + inflation_rate)
    disc_base = 1.0 + real_rate
    total = 0.0
    for t, s_mid in enumerate(curve.mid_year_survival):
        pay_prob = 1.0 if t < period_certain_years else s_mid
        total += pay_prob * (real_growth**t) * (disc_base ** -(t + HALF_YEAR))
    return total


def tips_ladder_pv_factor(years: int, real_rate: float) -> float:
    """Exact mid-year present value of a constant $1/yr riskless real TIPS ladder over `years`."""
    if years <= 0:
        raise ValueError(f"years must be strictly positive, got {years}")
    disc_base = 1.0 + real_rate
    return sum(disc_base ** -(t + HALF_YEAR) for t in range(years))


def _breakeven_age(
    params: SpiaParams,
    *,
    market_payout_rate: float,
    discounted: bool,
    max_years: int,
) -> float:
    """Interpolated survival age at which cumulative SPIA cashflows (or PV) cross 100% of premium."""
    cola = effective_cola_rate(params.cola_mode, params.inflation_rate)
    real_growth = (1.0 + cola) / (1.0 + params.inflation_rate)
    disc_base = 1.0 + params.real_rate
    cumulative = 0.0
    for t in range(max_years):
        flow = market_payout_rate * (real_growth**t)
        if discounted:
            flow *= disc_base ** -(t + HALF_YEAR)
        next_cum = cumulative + flow
        if next_cum >= 1.0:
            frac = (1.0 - cumulative) / flow if flow > 0.0 else 0.0
            return params.purchase_age + t + frac
        cumulative = next_cum
    return float(params.purchase_age + max_years)


def price_spia(
    params: SpiaParams,
    *,
    anchors: MortalityTableAnchors = DEFAULT_MORTALITY_ANCHORS,
) -> SpiaPricingResult:
    """Price a SPIA and decompose Money's Worth Ratio into load, adverse selection, and health edge."""
    curve_pop = survival_curve(params.purchase_age, params.sex, basis="general_pop", anchors=anchors)
    curve_ann = survival_curve(params.purchase_age, params.sex, basis="annuitant", anchors=anchors)
    curve_buyer = survival_curve(
        params.purchase_age,
        params.sex,
        basis="general_pop",
        health_multiplier=params.health_multiplier,
        anchors=anchors,
    )

    pv_pop = annuity_pv_factor(
        curve_pop,
        real_rate=params.real_rate,
        inflation_rate=params.inflation_rate,
        cola_mode=params.cola_mode,
        period_certain_years=params.period_certain_years,
    )
    pv_ann = annuity_pv_factor(
        curve_ann,
        real_rate=params.real_rate,
        inflation_rate=params.inflation_rate,
        cola_mode=params.cola_mode,
        period_certain_years=params.period_certain_years,
    )
    pv_buyer = annuity_pv_factor(
        curve_buyer,
        real_rate=params.real_rate,
        inflation_rate=params.inflation_rate,
        cola_mode=params.cola_mode,
        period_certain_years=params.period_certain_years,
    )

    fair_pop = 1.0 / pv_pop
    fair_ann = 1.0 / pv_ann
    market_rate = (1.0 - params.insurer_load) * fair_ann
    tips_rate = 1.0 / tips_ladder_pv_factor(params.planning_age - params.purchase_age, params.real_rate)
    credit_boost = market_rate - tips_rate

    mwr_fair = 1.0
    mwr_ann = 1.0 - params.insurer_load
    mwr_pop = market_rate * pv_pop
    mwr_buyer = market_rate * pv_buyer

    n_years = len(curve_buyer.mid_year_survival)
    be_real = _breakeven_age(params, market_payout_rate=market_rate, discounted=False, max_years=n_years)
    be_pv = _breakeven_age(params, market_payout_rate=market_rate, discounted=True, max_years=n_years)
    be_floor = int(math.floor(be_pv))
    be_frac = be_pv - be_floor
    prob_beat = (1.0 - be_frac) * survival_prob_at_age(curve_buyer, be_floor) + be_frac * survival_prob_at_age(
        curve_buyer, be_floor + 1
    )

    return SpiaPricingResult(
        fair_payout_rate_general_pop=fair_pop,
        fair_payout_rate_annuitant=fair_ann,
        market_payout_rate=market_rate,
        annual_initial_income_per_100k=market_rate * UNIT_PREMIUM,
        tips_ladder_payout_rate=tips_rate,
        mortality_credit_rate_boost=credit_boost,
        mortality_credit_annual_dollars=credit_boost * params.wealth,
        mwr_actuarially_fair=mwr_fair,
        mwr_annuitant=mwr_ann,
        mwr_general_pop=mwr_pop,
        mwr_buyer=mwr_buyer,
        load_wedge=mwr_ann - mwr_fair,
        adverse_selection_wedge=mwr_pop - mwr_ann,
        health_selection_edge=mwr_buyer - mwr_pop,
        breakeven_real_age=be_real,
        breakeven_pv_age=be_pv,
        prob_beat_breakeven_pv=prob_beat,
        life_expectancy_buyer=curve_buyer.life_expectancy,
        life_expectancy_general_pop=curve_pop.life_expectancy,
        life_expectancy_annuitant=curve_ann.life_expectancy,
        prob_survive_85=curve_buyer.prob_survive_85,
        prob_survive_90=curve_buyer.prob_survive_90,
        prob_survive_95=curve_buyer.prob_survive_95,
    )


def build_infl_regime_spia_paths(
    params: SpiaParams,
    market_rate: float,
    n_years: int,
    *,
    sigma_base: float = 0.025,
    infl_ref: float = 0.0225,
) -> tuple[tuple[float, ...], ...]:
    """Build 3-point symmetric inflation-regime SPIA payout paths for nominal/fixed-COLA contracts."""
    if params.cola_mode == "real_cpi" or params.inflation_rate <= 0.0:
        return ()
    cola = effective_cola_rate(params.cola_mode, params.inflation_rate)
    sigma = sigma_base * min(1.5, params.inflation_rate / infl_ref)
    states = (max(0.0, params.inflation_rate - sigma), params.inflation_rate, params.inflation_rate + sigma)
    return tuple(
        tuple(market_rate * (((1.0 + cola) / (1.0 + pi_r)) ** t) for t in range(n_years)) for pi_r in states
    )


def remaining_guarantee_pvs(
    spia_flows: tuple[float, ...], *, period_certain_years: int, real_rate: float
) -> tuple[float, ...]:
    """Present value at year t of remaining period-certain SPIA payments passing to estate on death."""
    n = len(spia_flows)
    if period_certain_years <= 0:
        return (0.0,) * n
    disc = 1.0 + real_rate
    return tuple(
        0.0
        if t >= period_certain_years
        else sum(
            spia_flows[k] * (disc ** -(k - t + HALF_YEAR)) for k in range(t + 1, min(period_certain_years, n))
        )
        for t in range(n)
    )
