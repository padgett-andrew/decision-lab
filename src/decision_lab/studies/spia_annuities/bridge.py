"""Pure early-retirement Pre-SS bridge model (DIY TIPS ladder vs. period-certain & temporary life SPIA)."""

from __future__ import annotations

from dataclasses import dataclass

from decision_lab.studies.spia_annuities.models import (
    HALF_YEAR,
    SpiaParams,
    tips_ladder_pv_factor,
)
from decision_lab.studies.spia_annuities.mortality import (
    DEFAULT_MORTALITY_ANCHORS,
    MortalityTableAnchors,
    survival_curve,
)

CORP_BRIDGE_SPREAD = 0.0075  # +75 bps investment-grade corporate bond spread over TIPS
BRIDGE_GROWTH_PREMIUM = 0.036  # 80/20 equity-tilted growth sleeve real risk premium over TIPS
BRIDGE_GROWTH_VOL = 0.128  # 80/20 growth sleeve annual real volatility
BPS_PER_UNIT = 10_000.0


@dataclass(frozen=True)
class EarlyRetirementBridgeResult:
    """Exact pre-Social-Security bridge comparison between TIPS ladder, period-certain SPIA, and temp life SPIA."""

    purchase_age: int
    ss_start_age: int
    bridge_years: int
    bridge_annual_real: float
    tips_bridge_cost: float
    tips_bridge_payout_rate: float
    period_certain_spia_cost: float
    period_certain_payout_rate: float
    period_certain_cost_diff: float
    period_certain_mortality_credit_bps: float
    temp_life_gross_payout_rate: float
    temp_life_net_payout_rate: float
    temp_life_mortality_credit_bps: float
    temp_life_cum_mortality_prob: float
    remaining_investable_wealth: float
    bridge_share_of_wealth: float


def evaluate_early_retirement_bridge(
    params: SpiaParams,
    *,
    anchors: MortalityTableAnchors = DEFAULT_MORTALITY_ANCHORS,
) -> EarlyRetirementBridgeResult | None:
    """Evaluate a pre-Social-Security income bridge when `purchase_age < ss_start_age` and SS > 0."""
    if params.purchase_age >= params.ss_start_age or params.ss_annual_real <= 0.0:
        return None

    bridge_years = params.ss_start_age - params.purchase_age
    bridge_annual_real = min(params.target_annual_spending, params.ss_annual_real)

    tips_pv = tips_ladder_pv_factor(bridge_years, params.real_rate)
    tips_payout_rate = 1.0 / tips_pv
    tips_cost = bridge_annual_real * tips_pv

    # Period-certain-only SPIA: ZERO mortality credits; backed by IG corporate spread minus insurer load
    corp_pv = tips_ladder_pv_factor(bridge_years, params.real_rate + CORP_BRIDGE_SPREAD)
    period_certain_rate = (1.0 - params.insurer_load) / corp_pv
    period_certain_cost = bridge_annual_real / period_certain_rate

    # Hypothetical temporary life-contingent annuity over [purchase_age, ss_start_age) on annuitant mortality
    curve_ann = survival_curve(params.purchase_age, params.sex, basis="annuitant", anchors=anchors)
    disc_base = 1.0 + params.real_rate
    temp_life_pv = sum(
        curve_ann.mid_year_survival[t] * (disc_base ** -(t + HALF_YEAR)) for t in range(bridge_years)
    )
    temp_life_gross_rate = 1.0 / temp_life_pv
    temp_life_net_rate = (1.0 - params.insurer_load) * temp_life_gross_rate
    temp_life_mort_bps = (temp_life_gross_rate - tips_payout_rate) * BPS_PER_UNIT
    temp_life_cum_mort = 1.0 - curve_ann.survival[bridge_years]

    remaining_wealth = max(0.0, params.wealth - tips_cost)
    bridge_share = min(1.0, tips_cost / params.wealth)

    return EarlyRetirementBridgeResult(
        purchase_age=params.purchase_age,
        ss_start_age=params.ss_start_age,
        bridge_years=bridge_years,
        bridge_annual_real=bridge_annual_real,
        tips_bridge_cost=tips_cost,
        tips_bridge_payout_rate=tips_payout_rate,
        period_certain_spia_cost=period_certain_cost,
        period_certain_payout_rate=period_certain_rate,
        period_certain_cost_diff=period_certain_cost - tips_cost,
        period_certain_mortality_credit_bps=0.0,
        temp_life_gross_payout_rate=temp_life_gross_rate,
        temp_life_net_payout_rate=temp_life_net_rate,
        temp_life_mortality_credit_bps=temp_life_mort_bps,
        temp_life_cum_mortality_prob=temp_life_cum_mort,
        remaining_investable_wealth=remaining_wealth,
        bridge_share_of_wealth=bridge_share,
    )
