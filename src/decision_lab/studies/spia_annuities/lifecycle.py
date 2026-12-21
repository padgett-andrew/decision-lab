"""Pure scale-normalized CRRA lifecycle utility, Yaari Euler drawdown, AEW, and optimal alpha*."""

from __future__ import annotations

import math
from dataclasses import dataclass

from decision_lab.studies.spia_annuities.models import (
    HALF_YEAR,
    SpiaParams,
    SpiaPricingResult,
    effective_cola_rate,
    price_spia,
    real_payout_path_per_dollar,
    tips_ladder_pv_factor,
)
from decision_lab.studies.spia_annuities.mortality import (
    DEFAULT_MORTALITY_ANCHORS,
    MortalityTableAnchors,
    SurvivalCurve,
    survival_curve,
)

CRRA_SCALE_DOLLARS, LOG_GAMMA_EPS = 50_000.0, 1e-6
BEQUEST_ANNUITY_YEARS, BEQUEST_TILT_SCALE = 10.0, 4.0
BEQUEST_FLOOR_MIN, BEQUEST_FLOOR_SHARE = 15_000.0, 0.35
SUBSISTENCE_MIN, SUBSISTENCE_SS_SHARE = 6_000.0, 0.25
LTC_SHOCK_PROB, LTC_SHOCK_OFFSET, LTC_SHOCK_MAX_AGE = 0.35, 17, 92
LTC_SHORTFALL_SPREAD_YEARS = 3
NOMINAL_INFL_SIGMA_BASE, NOMINAL_INFL_REF = 0.025, 0.0225
INFL_REGIME_WEIGHTS: tuple[float, float, float] = (0.25, 0.50, 0.25)
ALPHA_COARSE_STEPS, ALPHA_FINE_STEPS, RESERVE_GRID_STEPS = 20, 10, 10
BISECT_ITERS, AEW_BISECT_ITERS = 18, 18
AEW_MAX_FACTOR, AEW_UPPER_CAP, AEW_LOWER_FLOOR = 3.5, 10.0, 0.005
ZERO_WEALTH_EPS, UTILITY_TOL, AGE_85 = 1e-6, 1e-11, 85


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
    """Precomputed time vectors for fast, exact CRRA lifecycle evaluation and AEW bisection."""

    params: SpiaParams
    pricing: SpiaPricingResult
    curve: SurvivalCurve
    disc_factors: tuple[float, ...]
    beta_pows: tuple[float, ...]
    tilts: tuple[float, ...]
    unit_spia: tuple[float, ...]
    unit_spia_infl_regimes: tuple[tuple[float, ...], ...]
    bequest_ref: float
    shock_idx: int


def crra_utility(amount: float, gamma: float) -> float:
    """Scale-normalized CRRA utility preventing float64 cancellation for large dollar amounts."""
    scaled = max(amount, 1.0) / CRRA_SCALE_DOLLARS
    if abs(gamma - 1.0) < LOG_GAMMA_EPS:
        return math.log(scaled)
    one_minus_g = 1.0 - gamma
    return float((scaled**one_minus_g) / one_minus_g)


def _build_infl_regime_spia_paths(
    params: SpiaParams, market_rate: float, n_years: int
) -> tuple[tuple[float, ...], ...]:
    """Build 3-point symmetric inflation-regime SPIA payout paths for nominal/fixed-COLA contracts."""
    if params.cola_mode == "real_cpi" or params.inflation_rate <= 0.0:
        return ()
    cola = effective_cola_rate(params.cola_mode, params.inflation_rate)
    sigma = NOMINAL_INFL_SIGMA_BASE * min(1.5, params.inflation_rate / NOMINAL_INFL_REF)
    states = (max(0.0, params.inflation_rate - sigma), params.inflation_rate, params.inflation_rate + sigma)
    return tuple(
        tuple(market_rate * (((1.0 + cola) / (1.0 + pi_r)) ** t) for t in range(n_years)) for pi_r in states
    )


def build_lifecycle_context(
    params: SpiaParams,
    *,
    pricing: SpiaPricingResult | None = None,
    anchors: MortalityTableAnchors = DEFAULT_MORTALITY_ANCHORS,
) -> LifecycleContext:
    """Precompute discount, survival-tilt, and unit-SPIA schedules once per parameter set."""
    pr = price_spia(params, anchors=anchors) if pricing is None else pricing
    curve = survival_curve(
        params.purchase_age,
        params.sex,
        basis="general_pop",
        health_multiplier=params.health_multiplier,
        anchors=anchors,
    )
    n = len(curve.mid_year_survival)
    disc = 1.0 + params.real_rate
    beta = 1.0 / disc
    inv_gamma = 1.0 / params.risk_aversion
    w_beq = params.bequest_strength / (params.bequest_strength + BEQUEST_TILT_SCALE)
    unit_spia = real_payout_path_per_dollar(
        n_years=n,
        market_payout_rate=pr.market_payout_rate,
        cola_mode=params.cola_mode,
        inflation_rate=params.inflation_rate,
    )
    tips_years = params.planning_age - params.purchase_age
    baseline_spending = params.ss_annual_real + params.wealth / tips_ladder_pv_factor(tips_years, params.real_rate)
    shock_age = min(params.purchase_age + LTC_SHOCK_OFFSET, LTC_SHOCK_MAX_AGE)
    return LifecycleContext(
        params=params,
        pricing=pr,
        curve=curve,
        disc_factors=tuple(disc ** -(t + HALF_YEAR) for t in range(n)),
        beta_pows=tuple(beta**t for t in range(n)),
        tilts=tuple(((1.0 - w_beq) * max(s, 0.0) + w_beq) ** inv_gamma for s in curve.mid_year_survival),
        unit_spia=unit_spia,
        unit_spia_infl_regimes=_build_infl_regime_spia_paths(params, pr.market_payout_rate, n),
        bequest_ref=max(BEQUEST_FLOOR_MIN, BEQUEST_FLOOR_SHARE * baseline_spending),
        shock_idx=max(0, min(n - 1, shock_age - params.purchase_age)),
    )


def _remaining_guarantee_pvs(ctx: LifecycleContext, spia_flows: tuple[float, ...]) -> tuple[float, ...]:
    """Present value at year t of remaining period-certain SPIA payments passing to estate on death."""
    n = len(spia_flows)
    g_yrs = ctx.params.period_certain_years
    if g_yrs <= 0:
        return (0.0,) * n
    disc = 1.0 + ctx.params.real_rate
    return tuple(
        0.0
        if t >= g_yrs
        else sum(spia_flows[k] * (disc ** -(k - t + HALF_YEAR)) for k in range(t + 1, min(g_yrs, n)))
        for t in range(n)
    )


def _solve_yaari_drawdown(
    ctx: LifecycleContext, drawdown_wealth: float, y_floor: tuple[float, ...]
) -> tuple[list[float], list[float], int | None]:
    """Exact 1D Yaari Euler optimal consumption & liquid wealth trajectory for `drawdown_wealth`."""
    n = len(y_floor)
    if drawdown_wealth <= ZERO_WEALTH_EPS:
        return list(y_floor), [0.0] * n, None

    disc = 1.0 + ctx.params.real_rate
    disc_half = disc**-HALF_YEAR
    df, tilts = ctx.disc_factors, ctx.tilts
    lo, hi = 0.0, max(y_floor) + drawdown_wealth * (ctx.params.real_rate + 0.25) + 10_000.0
    while sum(max(0.0, hi * tilts[t] - y_floor[t]) * df[t] for t in range(n)) < drawdown_wealth:
        hi *= 2.0
    for _ in range(BISECT_ITERS):
        mid = 0.5 * (lo + hi)
        if sum(max(0.0, mid * tilts[t] - y_floor[t]) * df[t] for t in range(n)) < drawdown_wealth:
            lo = mid
        else:
            hi = mid

    c0 = 0.5 * (lo + hi)
    cons = [max(y_floor[t], c0 * tilts[t]) for t in range(n)]
    bal = [0.0] * n
    b_next = 0.0
    for t in range(n - 1, -1, -1):
        b_next = max(0.0, (cons[t] - y_floor[t]) * disc_half + b_next / disc)
        bal[t] = b_next
    return cons, bal, next((t for t in range(n) if bal[t] <= 1.0), None)


def _branch_expected_utility(
    ctx: LifecycleContext, c_arr: list[float], b_arr: list[float], guar_pvs: tuple[float, ...]
) -> tuple[float, float]:
    """Evaluate discounted CRRA consumption + Lockwood (2012) warm-glow bequest utility on one branch."""
    gamma, kappa = ctx.params.risk_aversion, ctx.params.bequest_strength
    s_mid, deaths, b_pow, beq_ref = (
        ctx.curve.mid_year_survival,
        ctx.curve.death_probs,
        ctx.beta_pows,
        ctx.bequest_ref,
    )
    u_tot, exp_beq = 0.0, 0.0
    for t, c_val in enumerate(c_arr):
        u_tot += b_pow[t] * s_mid[t] * crra_utility(c_val, gamma)
        estate = b_arr[t] + guar_pvs[t]
        exp_beq += deaths[t] * estate
        if kappa > 0.0:
            u_tot += b_pow[t] * deaths[t] * kappa * crra_utility(estate / BEQUEST_ANNUITY_YEARS + beq_ref, gamma)
    return u_tot, exp_beq


def score_lifecycle_path(
    ctx: LifecycleContext,
    cons: list[float],
    b_draw: list[float],
    reserve_wealth: float,
    guar_pvs: tuple[float, ...],
    spia_flows: tuple[float, ...] | None = None,
) -> tuple[float, float]:
    """Compute CRRA expected lifetime utility (including continuous LTC liquidity shock) and E[bequest]."""
    base_b = [reserve_wealth + val for val in b_draw]
    u_base, beq_base = _branch_expected_utility(ctx, cons, base_b, guar_pvs)
    if ctx.params.liquidity_shock_share <= 0.0:
        return u_base, beq_base

    n, t_s = len(cons), ctx.shock_idx
    shock_cost = ctx.params.liquidity_shock_share * ctx.params.wealth
    c_min = max(SUBSISTENCE_MIN, SUBSISTENCE_SS_SHARE * ctx.params.ss_annual_real)
    c_shock, b_shock, avail = list(cons), list(base_b), base_b[t_s]
    spia_arr = (0.0,) * n if spia_flows is None else spia_flows

    if avail >= shock_cost:
        rem_res = max(0.0, reserve_wealth - shock_cost)
        res_used = reserve_wealth - rem_res
        draw_scale = max(0.0, (b_draw[t_s] - (shock_cost - res_used)) / b_draw[t_s]) if b_draw[t_s] > 1.0 else 1.0
        for t in range(t_s, n):
            guar_t = ctx.params.ss_annual_real + spia_arr[t]
            draw_t = max(0.0, cons[t] - (guar_t + ctx.params.real_rate * reserve_wealth))
            b_shock[t] = rem_res + b_draw[t] * draw_scale
            c_shock[t] = max(c_min, guar_t + ctx.params.real_rate * rem_res + draw_scale * draw_t)
    else:
        annual_hit = (shock_cost - avail) / float(LTC_SHORTFALL_SPREAD_YEARS)
        for t in range(t_s, n):
            guar_t = ctx.params.ss_annual_real + spia_arr[t]
            b_shock[t] = 0.0
            extra = annual_hit if t < t_s + LTC_SHORTFALL_SPREAD_YEARS else 0.0
            c_shock[t] = max(c_min, guar_t - extra)

    u_shock, beq_shock = _branch_expected_utility(ctx, c_shock, b_shock, guar_pvs)
    return (
        (1.0 - LTC_SHOCK_PROB) * u_base + LTC_SHOCK_PROB * u_shock,
        (1.0 - LTC_SHOCK_PROB) * beq_base + LTC_SHOCK_PROB * beq_shock,
    )


def evaluate_allocation(
    ctx: LifecycleContext, *, alpha: float, reserve_share: float, wealth: float | None = None
) -> PathResult:
    """Evaluate a specific (annuity share, reserve share) allocation including nominal inflation risk."""
    w = ctx.params.wealth if wealth is None else wealth
    n = len(ctx.unit_spia)
    spia_flows = tuple(alpha * w * v for v in ctx.unit_spia)
    reserve_w = reserve_share * w
    drawdown_w = max(0.0, (1.0 - alpha - reserve_share) * w)
    res_inc = ctx.params.real_rate * reserve_w
    y_floor = tuple(ctx.params.ss_annual_real + spia_flows[t] + res_inc for t in range(n))

    cons, b_draw, dep_off = _solve_yaari_drawdown(ctx, drawdown_w, y_floor)
    guar_pvs = _remaining_guarantee_pvs(ctx, spia_flows)

    if alpha > 0.0 and ctx.unit_spia_infl_regimes:
        c_min = max(SUBSISTENCE_MIN, SUBSISTENCE_SS_SHARE * ctx.params.ss_annual_real)
        utility, exp_beq = 0.0, 0.0
        for weight, regime_unit in zip(INFL_REGIME_WEIGHTS, ctx.unit_spia_infl_regimes, strict=True):
            reg_spia = tuple(alpha * w * v for v in regime_unit)
            reg_cons = [max(c_min, cons[t] + (reg_spia[t] - spia_flows[t])) for t in range(n)]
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
    w = ctx.params.wealth if wealth is None else wealth
    max_res = max(0.0, 1.0 - alpha)
    best_r = 0.0
    best_res = evaluate_allocation(ctx, alpha=alpha, reserve_share=0.0, wealth=w)
    if max_res <= ZERO_WEALTH_EPS or (
        ctx.params.bequest_strength <= 0.0 and ctx.params.liquidity_shock_share <= 0.0
    ):
        return best_r, best_res

    candidates = [max_res * (k / float(RESERVE_GRID_STEPS)) for k in range(1, RESERVE_GRID_STEPS + 1)]
    target_res = (ctx.params.liquidity_shock_share * ctx.params.wealth) / w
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
        if _no_annuity_u(mid) < target_utility:
            lo = mid
        else:
            hi = mid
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
    ltc_boundary = max(0.0, 1.0 - params.liquidity_shock_share)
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
    guar_85 = params.ss_annual_real + best_alpha * params.wealth * ctx.unit_spia[idx_85]
    floor_share_85 = min(1.0, guar_85 / max(best_path.consumption[idx_85], 1.0))

    opt = OptimalAnnuitizationResult(
        optimal_annuity_share=best_alpha,
        optimal_reserve_share=best_reserve,
        optimal_drawdown_share=max(0.0, 1.0 - best_alpha - best_reserve),
        aew_optimal=aew_opt,
        aew_full_spia=aew_full,
        welfare_gain_dollars=(aew_opt - 1.0) * params.wealth,
        guaranteed_floor_share_at_85=floor_share_85,
    )
    return opt, best_path, full_path, ctx
