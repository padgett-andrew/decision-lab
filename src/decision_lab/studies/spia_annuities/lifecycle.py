"""Pure target-anchored CRRA & risk-neutral lifecycle utility, Yaari Euler drawdown, AEW, and optimal alpha*."""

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
    remaining_guarantee_pvs,
    ss_flow_schedule,
)
from decision_lab.studies.spia_annuities.mortality import (
    DEFAULT_MORTALITY_ANCHORS,
    MortalityTableAnchors,
    SurvivalCurve,
    survival_curve,
)

CRRA_SCALE_DOLLARS, LOG_GAMMA_EPS, RISK_NEUTRAL_EPS = 50_000.0, 1e-6, 0.05
SHORTFALL_GAMMA_MULT, SURPLUS_GAMMA_MULT = 1.25, 2.00
MIN_EULER_GAMMA, RISK_NEUTRAL_BEQUEST_SCALE = 0.5, 0.10
BEQUEST_ANNUITY_YEARS, BEQUEST_FLOOR_MIN, BEQUEST_FLOOR_SHARE = 10.0, 15_000.0, 0.35
SUBSISTENCE_MIN, SUBSISTENCE_SS_SHARE = 6_000.0, 0.25
LTC_SHOCK_MIN_AGE, LTC_SHOCK_OFFSET, LTC_SHOCK_MAX_AGE, LTC_SHORTFALL_SPREAD_YEARS = 82, 17, 92, 3
INFL_REGIME_WEIGHTS: tuple[float, float, float] = (0.25, 0.50, 0.25)
ALPHA_COARSE_STEPS, ALPHA_FINE_STEPS, RESERVE_GRID_STEPS = 20, 10, 5
BISECT_ITERS, AEW_BISECT_ITERS = 14, 14
AEW_MAX_FACTOR, AEW_UPPER_CAP, AEW_LOWER_FLOOR = 3.5, 10.0, 0.005
ZERO_WEALTH_EPS, UTILITY_TOL, EULER_ZERO_EPS, AGE_85 = 1e-6, 1e-11, 1e-12, 85


@dataclass(frozen=True)
class OptimalAnnuitizationResult:
    """Optimal partial annuitization split, AEW welfare gain, and late-life floor share."""

    optimal_annuity_share: float
    optimal_reserve_share: float
    optimal_drawdown_share: float
    aew_optimal: float
    aew_full_spia: float
    welfare_gain_dollars: float
    guaranteed_floor_share_at_85: float


@dataclass(frozen=True)
class PathResult:
    """Consumption, liquid wealth, and expected utility evaluation for a single allocation."""

    utility: float
    consumption: tuple[float, ...]
    liquid_wealth: tuple[float, ...]
    expected_bequest: float
    depletion_age: int | None


@dataclass(frozen=True)
class LifecycleContext:
    """Precomputed time vectors for fast, exact lifecycle evaluation and AEW bisection."""

    params: SpiaParams
    pricing: SpiaPricingResult
    curve: SurvivalCurve
    ss_flows: tuple[float, ...]
    disc_factors: tuple[float, ...]
    beta_pows: tuple[float, ...]
    s_eff: tuple[float, ...]
    tilts_up: tuple[float, ...]
    tilts_down: tuple[float, ...]
    inv_g_up: float
    inv_g_down: float
    df_sum: float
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


def build_lifecycle_context(
    params: SpiaParams,
    *,
    pricing: SpiaPricingResult | None = None,
    anchors: MortalityTableAnchors = DEFAULT_MORTALITY_ANCHORS,
) -> LifecycleContext:
    """Precompute discount, survival-tilt, Social Security, and unit-SPIA schedules once per parameter set."""
    pr = price_spia(params, anchors=anchors) if pricing is None else pricing
    curve = survival_curve(
        params.purchase_age,
        params.sex,
        basis="general_pop",
        health_multiplier=params.health_multiplier,
        anchors=anchors,
    )
    n, disc = len(curve.mid_year_survival), 1.0 + params.real_rate
    beta, eff_g = 1.0 / disc, max(params.risk_aversion, MIN_EULER_GAMMA)
    inv_up, inv_down = 1.0 / (eff_g * SURPLUS_GAMMA_MULT), 1.0 / (eff_g * SHORTFALL_GAMMA_MULT)
    s_eff = tuple(max(s, 0.0) for s in curve.mid_year_survival)
    unit_spia = real_payout_path_per_dollar(
        n_years=n,
        market_payout_rate=pr.market_payout_rate,
        cola_mode=params.cola_mode,
        inflation_rate=params.inflation_rate,
    )
    ss_flows = ss_flow_schedule(
        purchase_age=params.purchase_age,
        ss_start_age=params.ss_start_age,
        ss_annual_real=params.ss_annual_real,
        n_years=n,
    )
    shock_age = min(max(LTC_SHOCK_MIN_AGE, params.purchase_age + LTC_SHOCK_OFFSET), LTC_SHOCK_MAX_AGE)
    target = params.target_annual_spending
    disc_factors = tuple(disc ** -(t + HALF_YEAR) for t in range(n))
    return LifecycleContext(
        params=params,
        pricing=pr,
        curve=curve,
        ss_flows=ss_flows,
        disc_factors=disc_factors,
        beta_pows=tuple(beta**t for t in range(n)),
        s_eff=s_eff,
        tilts_up=tuple(target * (s**inv_up) if s > EULER_ZERO_EPS else 0.0 for s in s_eff),
        tilts_down=tuple(target * (s**inv_down) if s > EULER_ZERO_EPS else 0.0 for s in s_eff),
        inv_g_up=inv_up,
        inv_g_down=inv_down,
        df_sum=sum(disc_factors[t] * s_eff[t] for t in range(n)),
        unit_spia=unit_spia,
        unit_spia_infl_regimes=build_infl_regime_spia_paths(params, pr.market_payout_rate, n),
        bequest_ref=max(BEQUEST_FLOOR_MIN, BEQUEST_FLOOR_SHARE * target),
        shock_idx=max(0, min(n - 1, shock_age - params.purchase_age)),
    )


def _solve_yaari_drawdown(
    ctx: LifecycleContext, drawdown_wealth: float, y_floor: tuple[float, ...]
) -> tuple[list[float], list[float], int | None]:
    """Exact 1D Yaari Euler optimal consumption & liquid wealth trajectory for `drawdown_wealth`."""
    n = len(y_floor)
    if drawdown_wealth <= ZERO_WEALTH_EPS:
        return list(y_floor), [0.0] * n, None
    disc, df, s_eff = 1.0 + ctx.params.real_rate, ctx.disc_factors, ctx.s_eff
    t_up, t_dn, inv_up, inv_dn = ctx.tilts_up, ctx.tilts_down, ctx.inv_g_up, ctx.inv_g_down
    rng = range(n)

    def _pv_needed(mult: float) -> float:
        if mult <= EULER_ZERO_EPS:
            return 0.0
        s_u, s_d, total = mult**inv_up, mult**inv_dn, 0.0
        for t in rng:
            c_t = s_u * t_up[t] if mult * s_eff[t] >= 1.0 else s_d * t_dn[t]
            if c_t > y_floor[t]:
                total += (c_t - y_floor[t]) * df[t]
        return total

    est_ratio = max(1.0, (drawdown_wealth / max(ctx.df_sum * ctx.params.target_annual_spending, 1.0)) + 1.0)
    lo, hi = 0.0, max(2.0, est_ratio ** (1.0 / inv_up))
    while _pv_needed(hi) < drawdown_wealth:
        hi *= 2.0
    for _ in range(BISECT_ITERS):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _pv_needed(mid) < drawdown_wealth else (lo, mid)

    m0 = 0.5 * (lo + hi)
    s_u, s_d = (m0**inv_up, m0**inv_dn) if m0 > EULER_ZERO_EPS else (0.0, 0.0)
    cons = [max(y_floor[t], s_u * t_up[t] if m0 * s_eff[t] >= 1.0 else s_d * t_dn[t]) for t in rng]
    bal, b_next, disc_half = [0.0] * n, 0.0, disc**-HALF_YEAR
    for t in range(n - 1, -1, -1):
        b_next = max(0.0, (cons[t] - y_floor[t]) * disc_half + b_next / disc)
        bal[t] = b_next
    return cons, bal, next((t for t in rng if bal[t] <= 1.0), None)


def _crra_scalar(scaled: float, one_minus_g: float) -> float:
    return math.log(scaled) if abs(one_minus_g) < LOG_GAMMA_EPS else ((scaled**one_minus_g) - 1.0) / one_minus_g


def _branch_expected_utility(
    ctx: LifecycleContext, c_arr: list[float], b_arr: list[float], guar_pvs: tuple[float, ...]
) -> tuple[float, float]:
    """Evaluate discounted lifecycle utility (exact risk-neutral linear or target-anchored CRRA) + bequest."""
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
            estate = b_arr[t] + guar_pvs[t]
            exp_beq += deaths[t] * estate
            u_tot += df[t] * s_mid[t] * c_val * inv_t + b_pow[t] * deaths[t] * est_w * estate * inv_t
        return u_tot, exp_beq
    om_dn, om_up, om_b = 1.0 - gamma * SHORTFALL_GAMMA_MULT, 1.0 - gamma * SURPLUS_GAMMA_MULT, 1.0 - gamma
    for t, c_val in enumerate(c_arr):
        ratio = (c_val if c_val > 1.0 else 1.0) * inv_t
        u_tot += b_pow[t] * s_mid[t] * _crra_scalar(ratio, om_dn if ratio < 1.0 else om_up)
        estate = b_arr[t] + guar_pvs[t]
        exp_beq += deaths[t] * estate
        if kappa > 0.0:
            b_val = estate / BEQUEST_ANNUITY_YEARS + beq_ref
            u_tot += b_pow[t] * deaths[t] * kappa * _crra_scalar((b_val if b_val > 1.0 else 1.0) * inv_t, om_b)
    return u_tot, exp_beq


def score_lifecycle_path(
    ctx: LifecycleContext,
    cons: list[float],
    b_draw: list[float],
    reserve_wealth: float,
    guar_pvs: tuple[float, ...],
    spia_flows: tuple[float, ...] | None = None,
) -> tuple[float, float]:
    """Compute expected lifetime utility (including explicit LTC probability & dollar cost) and E[bequest]."""
    base_b = [reserve_wealth + val for val in b_draw]
    u_base, beq_base = _branch_expected_utility(ctx, cons, base_b, guar_pvs)
    ltc_prob, shock_cost = ctx.params.ltc_shock_prob, ctx.params.ltc_shock_cost
    if ltc_prob <= 0.0 or shock_cost <= 0.0:
        return u_base, beq_base
    n, t_s = len(cons), ctx.shock_idx
    c_shock, b_shock, avail = list(cons), list(base_b), base_b[t_s]
    spia_arr = (0.0,) * n if spia_flows is None else spia_flows
    if avail >= shock_cost:
        rem_res = max(0.0, reserve_wealth - shock_cost)
        res_used = reserve_wealth - rem_res
        draw_scale = max(0.0, (b_draw[t_s] - (shock_cost - res_used)) / b_draw[t_s]) if b_draw[t_s] > 1.0 else 1.0
        for t in range(t_s, n):
            guar_t = ctx.ss_flows[t] + spia_arr[t]
            c_min = max(SUBSISTENCE_MIN, SUBSISTENCE_SS_SHARE * ctx.ss_flows[t])
            draw_t = max(0.0, cons[t] - (guar_t + ctx.params.real_rate * reserve_wealth))
            b_shock[t] = rem_res + b_draw[t] * draw_scale
            c_shock[t] = max(c_min, guar_t + ctx.params.real_rate * rem_res + draw_scale * draw_t)
    else:
        annual_hit = (shock_cost - avail) / float(LTC_SHORTFALL_SPREAD_YEARS)
        for t in range(t_s, n):
            c_min = max(SUBSISTENCE_MIN, SUBSISTENCE_SS_SHARE * ctx.ss_flows[t])
            b_shock[t] = 0.0
            extra = annual_hit if t < t_s + LTC_SHORTFALL_SPREAD_YEARS else 0.0
            c_shock[t] = max(c_min, ctx.ss_flows[t] + spia_arr[t] - extra)
    u_shock, beq_shock = _branch_expected_utility(ctx, c_shock, b_shock, guar_pvs)
    return (1.0 - ltc_prob) * u_base + ltc_prob * u_shock, (1.0 - ltc_prob) * beq_base + ltc_prob * beq_shock


def evaluate_allocation(
    ctx: LifecycleContext, *, alpha: float, reserve_share: float, wealth: float | None = None
) -> PathResult:
    """Evaluate a specific (annuity share, reserve share) allocation including nominal inflation risk."""
    w, n = ctx.params.wealth if wealth is None else wealth, len(ctx.unit_spia)
    spia_flows = tuple(alpha * w * v for v in ctx.unit_spia)
    reserve_w, drawdown_w = reserve_share * w, max(0.0, (1.0 - alpha - reserve_share) * w)
    res_inc = ctx.params.real_rate * reserve_w
    y_floor = tuple(ctx.ss_flows[t] + spia_flows[t] + res_inc for t in range(n))
    cons, b_draw, dep_off = _solve_yaari_drawdown(ctx, drawdown_w, y_floor)
    guar_pvs = remaining_guarantee_pvs(
        spia_flows, period_certain_years=ctx.params.period_certain_years, real_rate=ctx.params.real_rate
    )

    if alpha > 0.0 and ctx.unit_spia_infl_regimes:
        utility, exp_beq = 0.0, 0.0
        for weight, regime_unit in zip(INFL_REGIME_WEIGHTS, ctx.unit_spia_infl_regimes, strict=True):
            reg_spia = tuple(alpha * w * v for v in regime_unit)
            reg_cons = [
                max(SUBSISTENCE_MIN, SUBSISTENCE_SS_SHARE * ctx.ss_flows[t], cons[t] + reg_spia[t] - spia_flows[t])
                for t in range(n)
            ]
            u_r, b_r = score_lifecycle_path(ctx, reg_cons, b_draw, reserve_w, guar_pvs, reg_spia)
            utility += weight * u_r
            exp_beq += weight * b_r
    else:
        utility, exp_beq = score_lifecycle_path(ctx, cons, b_draw, reserve_w, guar_pvs, spia_flows)
    return PathResult(
        utility=utility,
        consumption=tuple(cons),
        liquid_wealth=tuple(reserve_w + v for v in b_draw),
        expected_bequest=exp_beq,
        depletion_age=None if dep_off is None else ctx.params.purchase_age + dep_off,
    )


def best_reserve_for_alpha(
    ctx: LifecycleContext, *, alpha: float, wealth: float | None = None
) -> tuple[float, PathResult]:
    """Choose optimal liquid reserve share phi in [0, 1 - alpha] for a fixed annuity share alpha."""
    w, max_res = ctx.params.wealth if wealth is None else wealth, max(0.0, 1.0 - alpha)
    best_r, best_res = 0.0, evaluate_allocation(ctx, alpha=alpha, reserve_share=0.0, wealth=w)
    has_ltc = ctx.params.ltc_shock_prob > 0.0 and ctx.params.ltc_shock_cost > 0.0
    if max_res <= ZERO_WEALTH_EPS or (ctx.params.bequest_strength <= 0.0 and not has_ltc):
        return best_r, best_res
    candidates = [max_res * (k / float(RESERVE_GRID_STEPS)) for k in range(1, RESERVE_GRID_STEPS + 1)]
    target_res = ctx.params.ltc_shock_cost / w if has_ltc else 0.0
    if 0.0 < target_res < max_res:
        candidates.append(target_res)
    for r_share in candidates:
        res = evaluate_allocation(ctx, alpha=alpha, reserve_share=r_share, wealth=w)
        if res.utility > best_res.utility:
            best_r, best_res = r_share, res
    return best_r, best_res


def solve_aew(ctx: LifecycleContext, *, target_utility: float, baseline_utility: float) -> float:
    """Solve for Annuity Equivalent Wealth factor lambda s.t. U(alpha=0; lambda * W) = target_utility."""
    if abs(target_utility - baseline_utility) <= UTILITY_TOL:
        return 1.0

    def _no_annuity_u(scale: float) -> float:
        return best_reserve_for_alpha(ctx, alpha=0.0, wealth=scale * ctx.params.wealth)[1].utility

    if target_utility > baseline_utility:
        lo, hi = 1.0, AEW_MAX_FACTOR
        while _no_annuity_u(hi) < target_utility and hi < AEW_UPPER_CAP:
            hi *= 1.5
    else:
        lo, hi = 0.05, 1.0
        while _no_annuity_u(lo) > target_utility and lo > AEW_LOWER_FLOOR:
            lo *= 0.5
    for _ in range(AEW_BISECT_ITERS):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _no_annuity_u(mid) < target_utility else (lo, mid)
    return 0.5 * (lo + hi)


def optimize_annuitization(
    params: SpiaParams,
    *,
    pricing: SpiaPricingResult | None = None,
    anchors: MortalityTableAnchors = DEFAULT_MORTALITY_ANCHORS,
    compute_full_aew: bool = True,
) -> tuple[OptimalAnnuitizationResult, PathResult, PathResult, LifecycleContext]:
    """Find optimal partial annuitization share alpha*, reserve share, and exact AEW."""
    ctx = build_lifecycle_context(params, pricing=pricing, anchors=anchors)
    _, base_res = best_reserve_for_alpha(ctx, alpha=0.0)
    best_alpha, best_reserve, best_path = 0.0, 0.0, base_res
    coarse_alphas = [step / float(ALPHA_COARSE_STEPS) for step in range(ALPHA_COARSE_STEPS + 1)]
    if params.ltc_shock_prob > 0.0 and params.ltc_shock_cost > 0.0:
        ltc_boundary = max(0.0, 1.0 - params.ltc_shock_cost / params.wealth)
        if 0.0 < ltc_boundary < 1.0:
            coarse_alphas.append(ltc_boundary)
    for alpha in coarse_alphas:
        r_share, res = best_reserve_for_alpha(ctx, alpha=alpha)
        if res.utility > best_path.utility:
            best_alpha, best_reserve, best_path = alpha, r_share, res
    lo_a, hi_a = max(0.0, best_alpha - 0.05), min(1.0, best_alpha + 0.05)
    for step in range(ALPHA_FINE_STEPS + 1):
        alpha = lo_a + (hi_a - lo_a) * (step / float(ALPHA_FINE_STEPS))
        r_share, res = best_reserve_for_alpha(ctx, alpha=alpha)
        if res.utility > best_path.utility:
            best_alpha, best_reserve, best_path = alpha, r_share, res
    full_path = evaluate_allocation(ctx, alpha=1.0, reserve_share=0.0)
    aew_opt = max(1.0, solve_aew(ctx, target_utility=best_path.utility, baseline_utility=base_res.utility))
    aew_full = (
        solve_aew(ctx, target_utility=full_path.utility, baseline_utility=base_res.utility)
        if compute_full_aew
        else aew_opt
    )
    idx_85 = max(0, min(len(best_path.consumption) - 1, AGE_85 - params.purchase_age))
    guar_85 = ctx.ss_flows[idx_85] + best_alpha * params.wealth * ctx.unit_spia[idx_85]
    opt = OptimalAnnuitizationResult(
        optimal_annuity_share=best_alpha,
        optimal_reserve_share=best_reserve,
        optimal_drawdown_share=max(0.0, 1.0 - best_alpha - best_reserve),
        aew_optimal=aew_opt,
        aew_full_spia=aew_full,
        welfare_gain_dollars=(aew_opt - 1.0) * params.wealth,
        guaranteed_floor_share_at_85=min(1.0, guar_85 / max(best_path.consumption[idx_85], 1.0)),
    )
    return opt, best_path, full_path, ctx
