"""Pure target-anchored CRRA & risk-neutral utility, multi-account lifecycle context, and path scoring."""

from __future__ import annotations

import math
from dataclasses import dataclass

from decision_lab.studies.spia_annuities.models import (
    HALF_YEAR,
    SpiaParams,
    SpiaPricingResult,
    build_infl_regime_spia_paths,
    price_spia,
    real_payout_path_per_dollar,
    ss_flow_schedule,
)
from decision_lab.studies.spia_annuities.mortality import (
    DEFAULT_MORTALITY_ANCHORS,
    MortalityTableAnchors,
    SurvivalCurve,
    survival_curve,
)
from decision_lab.studies.spia_annuities.tax import (
    RISK_NEUTRAL_EPS,
    LiquidBucketProfile,
    PortfolioTaxContext,
    SpiaContractTaxInput,
    build_portfolio_tax_context,
)

CRRA_SCALE_DOLLARS, LOG_GAMMA_EPS = 50_000.0, 1e-6
SHORTFALL_GAMMA_MULT, SURPLUS_GAMMA_MULT = 1.25, 2.00
MIN_EULER_GAMMA, RISK_NEUTRAL_BEQUEST_SCALE = 0.5, 0.10
BEQUEST_ANNUITY_YEARS, BEQUEST_FLOOR_MIN, BEQUEST_FLOOR_SHARE = 10.0, 15_000.0, 0.35
SUBSISTENCE_MIN, SUBSISTENCE_SS_SHARE = 6_000.0, 0.25
LTC_SHOCK_MIN_AGE, LTC_SHOCK_OFFSET, LTC_SHOCK_MAX_AGE, LTC_SHORTFALL_SPREAD_YEARS = 82, 17, 92, 3
EULER_ZERO_EPS = 1e-12


@dataclass(frozen=True)
class PathResult:
    """After-tax consumption, gross liquid wealth, and expected utility for a single allocation."""

    utility: float
    consumption: tuple[float, ...]
    liquid_wealth: tuple[float, ...]
    expected_bequest: float
    depletion_age: int | None


@dataclass(frozen=True)
class EulerVectors:
    """Discount and survival-tilt vectors for a specific liquid certainty-equivalent real return."""

    disc_liq: float
    liq_disc_factors: tuple[float, ...]
    s_tilt: tuple[float, ...]
    tilts_up: tuple[float, ...]
    tilts_down: tuple[float, ...]
    df_sum: float


@dataclass(frozen=True)
class LifecycleContext:
    """Precomputed time vectors for fast, exact multi-account after-tax lifecycle evaluation."""

    params: SpiaParams
    pricing: SpiaPricingResult
    curve: SurvivalCurve
    portfolio_tax: PortfolioTaxContext
    ss_flows: tuple[float, ...]
    disc_factors: tuple[float, ...]
    beta_pows: tuple[float, ...]
    s_eff: tuple[float, ...]
    inv_g_up: float
    inv_g_down: float
    base_euler: EulerVectors
    unit_spia: tuple[float, ...]
    unit_spia_infl_regimes: tuple[tuple[float, ...], ...]
    bequest_ref: float
    shock_idx: int


def crra_utility(amount: float, gamma: float, *, scale: float = CRRA_SCALE_DOLLARS) -> float:
    """Continuous scale-normalized CRRA utility ((x^(1-g)-1)/(1-g)), smoothly spanning g=0 and g=1."""
    scaled = max(amount, 1.0) / max(scale, 1.0)
    if abs(gamma - 1.0) < LOG_GAMMA_EPS:
        return math.log(scaled)
    one_minus_g = 1.0 - gamma
    return float(((scaled**one_minus_g) - 1.0) / one_minus_g)


def spending_utility(amount: float, target_spending: float, gamma: float) -> float:
    """C1 target-anchored utility with exact linear risk-neutral limit (gamma < 0.05)."""
    target = max(target_spending, 1.0)
    ratio = max(amount, 1.0) / target
    if gamma < RISK_NEUTRAL_EPS:
        return ratio - 1.0
    g_eff = gamma * SHORTFALL_GAMMA_MULT if ratio < 1.0 else gamma * SURPLUS_GAMMA_MULT
    return crra_utility(amount, g_eff, scale=target)


def build_euler_vectors(
    *,
    s_eff: tuple[float, ...],
    real_rate: float,
    liquid_ce_return: float,
    target_spending: float,
    inv_g_up: float,
    inv_g_down: float,
) -> EulerVectors:
    """Build exact Merton-Yaari Euler consumption tilt vectors for a liquid certainty-equivalent return."""
    n = len(s_eff)
    beta = 1.0 / (1.0 + real_rate)
    disc_liq = 1.0 + liquid_ce_return
    s_tilt = tuple(s_eff[t] * ((beta * disc_liq) ** t) for t in range(n))
    liq_df = tuple(disc_liq ** -(t + HALF_YEAR) for t in range(n))
    return EulerVectors(
        disc_liq=disc_liq,
        liq_disc_factors=liq_df,
        s_tilt=s_tilt,
        tilts_up=tuple(target_spending * (s**inv_g_up) if s > EULER_ZERO_EPS else 0.0 for s in s_tilt),
        tilts_down=tuple(target_spending * (s**inv_g_down) if s > EULER_ZERO_EPS else 0.0 for s in s_tilt),
        df_sum=sum(liq_df[t] * s_eff[t] for t in range(n)),
    )


def build_lifecycle_context(
    params: SpiaParams,
    *,
    pricing: SpiaPricingResult | None = None,
    anchors: MortalityTableAnchors = DEFAULT_MORTALITY_ANCHORS,
    allow_liquid_equities: bool = True,
) -> LifecycleContext:
    """Precompute discount, survival, 3-bucket tax factors, Social Security, and unit-SPIA vectors."""
    pr = price_spia(params, anchors=anchors) if pricing is None else pricing
    curve = survival_curve(
        params.purchase_age,
        params.sex,
        basis="general_pop",
        health_multiplier=params.health_multiplier,
        anchors=anchors,
    )
    n = len(curve.mid_year_survival)
    unit_spia = real_payout_path_per_dollar(
        n_years=n,
        market_payout_rate=pr.market_payout_rate,
        cola_mode=params.cola_mode,
        inflation_rate=params.inflation_rate,
    )
    portfolio_tax = build_portfolio_tax_context(
        params.balances,
        params.marginal_tax_rate,
        params.embedded_gain_share,
        SpiaContractTaxInput(
            real_rate=params.real_rate,
            risk_aversion=params.risk_aversion,
            market_payout_rate=pr.market_payout_rate,
            life_expectancy_annuitant=pr.life_expectancy_annuitant,
            period_certain_years=params.period_certain_years,
            curve_buyer=curve,
            unit_spia=unit_spia,
        ),
        allow_liquid_equities=allow_liquid_equities,
    )
    infl_gross = build_infl_regime_spia_paths(params, pr.market_payout_rate, n)
    disc_real = 1.0 + params.real_rate
    beta = 1.0 / disc_real
    eff_g = max(params.risk_aversion, MIN_EULER_GAMMA)
    inv_up, inv_down = 1.0 / (eff_g * SURPLUS_GAMMA_MULT), 1.0 / (eff_g * SHORTFALL_GAMMA_MULT)
    s_eff = tuple(max(s, 0.0) for s in curve.mid_year_survival)
    base_euler = build_euler_vectors(
        s_eff=s_eff,
        real_rate=params.real_rate,
        liquid_ce_return=portfolio_tax.base_liquid.liquid_ce_real_return,
        target_spending=params.target_annual_spending,
        inv_g_up=inv_up,
        inv_g_down=inv_down,
    )
    ss_flows = ss_flow_schedule(
        purchase_age=params.purchase_age,
        ss_start_age=params.ss_start_age,
        ss_annual_real=params.ss_annual_real,
        n_years=n,
    )
    shock_age = min(max(LTC_SHOCK_MIN_AGE, params.purchase_age + LTC_SHOCK_OFFSET), LTC_SHOCK_MAX_AGE)
    target = params.target_annual_spending
    return LifecycleContext(
        params=params,
        pricing=pr,
        curve=curve,
        portfolio_tax=portfolio_tax,
        ss_flows=ss_flows,
        disc_factors=tuple(disc_real ** -(t + HALF_YEAR) for t in range(n)),
        beta_pows=tuple(beta**t for t in range(n)),
        s_eff=s_eff,
        inv_g_up=inv_up,
        inv_g_down=inv_down,
        base_euler=base_euler,
        unit_spia=unit_spia,
        unit_spia_infl_regimes=infl_gross,
        bequest_ref=max(BEQUEST_FLOOR_MIN, BEQUEST_FLOOR_SHARE * target),
        shock_idx=max(0, min(n - 1, shock_age - params.purchase_age)),
    )


def _crra_scalar(scaled: float, one_minus_g: float) -> float:
    return math.log(scaled) if abs(one_minus_g) < LOG_GAMMA_EPS else ((scaled**one_minus_g) - 1.0) / one_minus_g


def _branch_expected_utility(
    ctx: LifecycleContext,
    c_arr: list[float],
    b_gross_arr: list[float],
    guar_pvs: tuple[float, ...],
    beq_net: float,
) -> tuple[float, float]:
    """Evaluate discounted after-tax lifecycle utility and after-tax expected bequest."""
    gamma, kappa, target = ctx.params.risk_aversion, ctx.params.bequest_strength, ctx.params.target_annual_spending
    s_mid, deaths, b_pow, df, beq_ref = (
        ctx.curve.mid_year_survival,
        ctx.curve.death_probs,
        ctx.beta_pows,
        ctx.disc_factors,
        ctx.bequest_ref,
    )
    inv_t = 1.0 / max(target, 1.0)
    u_tot, exp_beq = 0.0, 0.0
    if gamma < RISK_NEUTRAL_EPS:
        est_w = 1.0 + RISK_NEUTRAL_BEQUEST_SCALE * kappa
        for t, c_val in enumerate(c_arr):
            estate = b_gross_arr[t] * beq_net + guar_pvs[t]
            exp_beq += deaths[t] * estate
            u_tot += df[t] * s_mid[t] * c_val * inv_t + b_pow[t] * deaths[t] * est_w * estate * inv_t
        return u_tot, exp_beq
    om_dn, om_up, om_b = 1.0 - gamma * SHORTFALL_GAMMA_MULT, 1.0 - gamma * SURPLUS_GAMMA_MULT, 1.0 - gamma
    for t, c_val in enumerate(c_arr):
        ratio = (c_val if c_val > 1.0 else 1.0) * inv_t
        u_tot += b_pow[t] * s_mid[t] * _crra_scalar(ratio, om_dn if ratio < 1.0 else om_up)
        estate = b_gross_arr[t] * beq_net + guar_pvs[t]
        exp_beq += deaths[t] * estate
        if kappa > 0.0:
            b_val = estate / BEQUEST_ANNUITY_YEARS + beq_ref
            u_tot += b_pow[t] * deaths[t] * kappa * _crra_scalar((b_val if b_val > 1.0 else 1.0) * inv_t, om_b)
    return u_tot, exp_beq


@dataclass(frozen=True)
class PathScoreInput:
    """Bundled path arrays for clean, low-arity after-tax lifecycle scoring."""

    cons: list[float]
    b_draw_gross: list[float]
    reserve_wealth_gross: float
    guar_pvs: tuple[float, ...]
    liquid_profile: LiquidBucketProfile
    spia_flows_net: tuple[float, ...] | None = None


def score_lifecycle_path(ctx: LifecycleContext, inp: PathScoreInput) -> tuple[float, float]:
    """Compute expected lifetime utility (including after-tax LTC care bill) and after-tax E[bequest]."""
    liq = inp.liquid_profile
    base_b = [inp.reserve_wealth_gross + val for val in inp.b_draw_gross]
    u_base, beq_base = _branch_expected_utility(ctx, inp.cons, base_b, inp.guar_pvs, liq.bequest_net_factor)
    ltc_prob, shock_cost = ctx.params.ltc_shock_prob, ctx.params.ltc_shock_cost
    if ltc_prob <= 0.0 or shock_cost <= 0.0:
        return u_base, beq_base
    n, t_s, w_net, r_res = len(inp.cons), ctx.shock_idx, liq.withdrawal_net_factor, liq.reserve_real_return
    gross_shock = shock_cost / w_net
    c_shock, b_shock, avail_gross = list(inp.cons), list(base_b), base_b[t_s]
    spia_arr = (0.0,) * n if inp.spia_flows_net is None else inp.spia_flows_net
    res_inc_net = r_res * inp.reserve_wealth_gross * w_net
    if avail_gross >= gross_shock:
        rem_res = max(0.0, inp.reserve_wealth_gross - gross_shock)
        res_used = inp.reserve_wealth_gross - rem_res
        draw_scale = (
            max(0.0, (inp.b_draw_gross[t_s] - (gross_shock - res_used)) / inp.b_draw_gross[t_s])
            if inp.b_draw_gross[t_s] > 1.0
            else 1.0
        )
        for t in range(t_s, n):
            guar_t = ctx.ss_flows[t] + spia_arr[t]
            c_min = max(SUBSISTENCE_MIN, SUBSISTENCE_SS_SHARE * ctx.ss_flows[t])
            draw_t = max(0.0, inp.cons[t] - (guar_t + res_inc_net))
            b_shock[t] = rem_res + inp.b_draw_gross[t] * draw_scale
            c_shock[t] = max(c_min, guar_t + r_res * rem_res * w_net + draw_scale * draw_t)
    else:
        annual_hit = (shock_cost - avail_gross * w_net) / float(LTC_SHORTFALL_SPREAD_YEARS)
        for t in range(t_s, n):
            c_min = max(SUBSISTENCE_MIN, SUBSISTENCE_SS_SHARE * ctx.ss_flows[t])
            b_shock[t] = 0.0
            extra = annual_hit if t < t_s + LTC_SHORTFALL_SPREAD_YEARS else 0.0
            c_shock[t] = max(c_min, ctx.ss_flows[t] + spia_arr[t] - extra)
    u_shock, beq_shock = _branch_expected_utility(ctx, c_shock, b_shock, inp.guar_pvs, liq.bequest_net_factor)
    return (1.0 - ltc_prob) * u_base + ltc_prob * u_shock, (1.0 - ltc_prob) * beq_base + ltc_prob * beq_shock
