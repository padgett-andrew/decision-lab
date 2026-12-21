"""Pure Social Security claiming & 67->70 Delayed Retirement Credit bridge model ("Benchmark Public SPIA")."""

from __future__ import annotations

from dataclasses import dataclass

from decision_lab.studies.spia_annuities.models import (
    HALF_YEAR,
    SpiaParams,
    price_spia,
    tips_ladder_pv_factor,
)
from decision_lab.studies.spia_annuities.mortality import (
    DEFAULT_MORTALITY_ANCHORS,
    MortalityTableAnchors,
    SurvivalCurve,
    survival_curve,
)

# Exact statutory SSA rules for cohorts born 1960+ (FRA = 67)
SS_EARLY_AGE = 62
SS_FRA_AGE = 67
SS_MAX_DELAY_AGE = 70
SS_FACTOR_62 = 0.70
SS_FACTOR_67 = 1.00
SS_FACTOR_70 = 1.24
SS_BRIDGE_YEARS = 3
HEALTHY_BRIDGE_MULT = 0.70
CUM_AGE_85 = 85
CUM_AGE_90 = 90


@dataclass(frozen=True)
class SocialSecurityClaimOptionResult:
    """Actuarial lifetime value of claiming Social Security at 62, 67, or 70."""

    claim_age: int
    benefit_factor: float
    annual_real_benefit: float
    pv_at_62_general_pop: float
    pv_at_62_healthy: float
    pv_at_62_female: float
    cumulative_real_at_85: float
    cumulative_real_at_90: float


@dataclass(frozen=True)
class SocialSecurityBridgeResult:
    """Comparison of delaying Social Security (67->70) as a public SPIA vs. private market SPIAs."""

    pia_annual_real: float
    real_rate: float
    insurer_load: float
    claiming_options: tuple[SocialSecurityClaimOptionResult, ...]
    bridge_tips_cost_at_67: float
    extra_annual_real_benefit: float
    implied_real_payout_rate_on_bridge_67: float
    implied_immediate_real_payout_rate_at_70: float
    private_real_spia_payout_rate_at_70: float
    private_nominal_spia_payout_rate_at_70: float
    mwr_delay_general_pop: float
    mwr_delay_healthy: float
    mwr_delay_female: float
    mwr_private_real_spia_general_pop: float
    mwr_private_real_spia_healthy: float
    breakeven_age_real: float
    breakeven_age_pv: float


def _ss_pv_at_62(curve_62: SurvivalCurve, *, claim_age: int, annual_benefit: float, real_rate: float) -> float:
    """Expected real present value at age 62 of Social Security claimed at `claim_age`."""
    start_offset = claim_age - SS_EARLY_AGE
    disc_base = 1.0 + real_rate
    return sum(
        curve_62.mid_year_survival[t] * annual_benefit * (disc_base ** -(t + HALF_YEAR))
        for t in range(start_offset, len(curve_62.mid_year_survival))
    )


def _ss_delay_mwr_67_to_70(curve_67: SurvivalCurve, *, real_rate: float) -> float:
    """Actuarial MWR of foregoing 3 years of FRA benefits (67-69) for +24% real lifelong benefit at 70."""
    disc_base = 1.0 + real_rate
    pv_foregone = sum(
        curve_67.mid_year_survival[t] * (disc_base ** -(t + HALF_YEAR)) for t in range(SS_BRIDGE_YEARS)
    )
    extra_factor = SS_FACTOR_70 - SS_FACTOR_67
    pv_gain = sum(
        curve_67.mid_year_survival[t] * extra_factor * (disc_base ** -(t + HALF_YEAR))
        for t in range(SS_BRIDGE_YEARS, len(curve_67.mid_year_survival))
    )
    return pv_gain / pv_foregone


def evaluate_social_security_bridge(
    *,
    pia_annual_real: float = 30_000.0,
    real_rate: float = 0.02,
    inflation_rate: float = 0.0225,
    insurer_load: float = 0.05,
    anchors: MortalityTableAnchors = DEFAULT_MORTALITY_ANCHORS,
) -> SocialSecurityBridgeResult:
    """Evaluate Social Security claiming (62 / 67 / 70) and the 67->70 bridge vs. private SPIAs."""
    c62_pop = survival_curve(SS_EARLY_AGE, "unisex", basis="general_pop", anchors=anchors)
    c62_healthy = survival_curve(
        SS_EARLY_AGE, "unisex", basis="general_pop", health_multiplier=HEALTHY_BRIDGE_MULT, anchors=anchors
    )
    c62_female = survival_curve(SS_EARLY_AGE, "female", basis="general_pop", anchors=anchors)

    options: list[SocialSecurityClaimOptionResult] = []
    for age, factor in (
        (SS_EARLY_AGE, SS_FACTOR_62),
        (SS_FRA_AGE, SS_FACTOR_67),
        (SS_MAX_DELAY_AGE, SS_FACTOR_70),
    ):
        annual = pia_annual_real * factor
        options.append(
            SocialSecurityClaimOptionResult(
                claim_age=age,
                benefit_factor=factor,
                annual_real_benefit=annual,
                pv_at_62_general_pop=_ss_pv_at_62(
                    c62_pop, claim_age=age, annual_benefit=annual, real_rate=real_rate
                ),
                pv_at_62_healthy=_ss_pv_at_62(
                    c62_healthy, claim_age=age, annual_benefit=annual, real_rate=real_rate
                ),
                pv_at_62_female=_ss_pv_at_62(
                    c62_female, claim_age=age, annual_benefit=annual, real_rate=real_rate
                ),
                cumulative_real_at_85=annual * max(0, CUM_AGE_85 - age),
                cumulative_real_at_90=annual * max(0, CUM_AGE_90 - age),
            )
        )

    bridge_tips_cost = pia_annual_real * tips_ladder_pv_factor(SS_BRIDGE_YEARS, real_rate)
    extra_annual = (SS_FACTOR_70 - SS_FACTOR_67) * pia_annual_real
    rate_on_bridge_67 = extra_annual / bridge_tips_cost
    rate_immediate_70 = extra_annual / (bridge_tips_cost * ((1.0 + real_rate) ** SS_BRIDGE_YEARS))

    p70_real_pop = price_spia(
        SpiaParams(
            purchase_age=SS_MAX_DELAY_AGE,
            sex="unisex",
            real_rate=real_rate,
            inflation_rate=inflation_rate,
            insurer_load=insurer_load,
            cola_mode="real_cpi",
            health_multiplier=1.0,
        ),
        anchors=anchors,
    )
    p70_real_healthy = price_spia(
        SpiaParams(
            purchase_age=SS_MAX_DELAY_AGE,
            sex="unisex",
            real_rate=real_rate,
            inflation_rate=inflation_rate,
            insurer_load=insurer_load,
            cola_mode="real_cpi",
            health_multiplier=HEALTHY_BRIDGE_MULT,
        ),
        anchors=anchors,
    )
    p70_nom = price_spia(
        SpiaParams(
            purchase_age=SS_MAX_DELAY_AGE,
            sex="unisex",
            real_rate=real_rate,
            inflation_rate=inflation_rate,
            insurer_load=insurer_load,
            cola_mode="nominal",
            health_multiplier=1.0,
        ),
        anchors=anchors,
    )

    c67_pop = survival_curve(SS_FRA_AGE, "unisex", basis="general_pop", anchors=anchors)
    c67_healthy = survival_curve(
        SS_FRA_AGE, "unisex", basis="general_pop", health_multiplier=HEALTHY_BRIDGE_MULT, anchors=anchors
    )
    c67_female = survival_curve(SS_FRA_AGE, "female", basis="general_pop", anchors=anchors)

    be_real = SS_MAX_DELAY_AGE + (SS_BRIDGE_YEARS * SS_FACTOR_67) / (SS_FACTOR_70 - SS_FACTOR_67)
    disc_base = 1.0 + real_rate
    cum_gain_pv = 0.0
    be_pv = float(SS_MAX_DELAY_AGE + 45)
    for t in range(SS_BRIDGE_YEARS, len(c67_pop.mid_year_survival)):
        step_pv = extra_annual * (disc_base ** -(t + HALF_YEAR))
        if cum_gain_pv + step_pv >= bridge_tips_cost:
            be_pv = SS_FRA_AGE + t + (bridge_tips_cost - cum_gain_pv) / step_pv
            break
        cum_gain_pv += step_pv

    return SocialSecurityBridgeResult(
        pia_annual_real=pia_annual_real,
        real_rate=real_rate,
        insurer_load=insurer_load,
        claiming_options=tuple(options),
        bridge_tips_cost_at_67=bridge_tips_cost,
        extra_annual_real_benefit=extra_annual,
        implied_real_payout_rate_on_bridge_67=rate_on_bridge_67,
        implied_immediate_real_payout_rate_at_70=rate_immediate_70,
        private_real_spia_payout_rate_at_70=p70_real_pop.market_payout_rate,
        private_nominal_spia_payout_rate_at_70=p70_nom.market_payout_rate,
        mwr_delay_general_pop=_ss_delay_mwr_67_to_70(c67_pop, real_rate=real_rate),
        mwr_delay_healthy=_ss_delay_mwr_67_to_70(c67_healthy, real_rate=real_rate),
        mwr_delay_female=_ss_delay_mwr_67_to_70(c67_female, real_rate=real_rate),
        mwr_private_real_spia_general_pop=p70_real_pop.mwr_buyer,
        mwr_private_real_spia_healthy=p70_real_healthy.mwr_buyer,
        breakeven_age_real=be_real,
        breakeven_age_pv=be_pv,
    )
