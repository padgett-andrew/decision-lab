"""Pure Yaari-Merton Euler drawdown, reserve optimization, AEW bisection, and optimal alpha*."""

from __future__ import annotations

from dataclasses import dataclass

from decision_lab.studies.spia_annuities.models import (
    HALF_YEAR,
    SpiaParams,
    SpiaPricingResult,
    remaining_guarantee_pvs,
)
from decision_lab.studies.spia_annuities.mortality import (
    DEFAULT_MORTALITY_ANCHORS,
    MortalityTableAnchors,
)
from decision_lab.studies.spia_annuities.utility import (
    BEQUEST_ANNUITY_YEARS,
    EULER_ZERO_EPS,
    LOG_GAMMA_EPS,
    LTC_SHORTFALL_SPREAD_YEARS,
    SHORTFALL_GAMMA_MULT,
    SUBSISTENCE_MIN,
    SUBSISTENCE_SS_SHARE,
    SURPLUS_GAMMA_MULT,
    LifecycleContext,
    PathResult,
    build_lifecycle_context,
    crra_utility,
    score_lifecycle_path,
    spending_utility,
)

__all__ = [
    "BEQUEST_ANNUITY_YEARS",
    "LOG_GAMMA_EPS",
    "LTC_SHORTFALL_SPREAD_YEARS",
    "SHORTFALL_GAMMA_MULT",
    "SUBSISTENCE_MIN",
    "SUBSISTENCE_SS_SHARE",
    "SURPLUS_GAMMA_MULT",
    "LifecycleContext",
    "OptimalAnnuitizationResult",
    "PathResult",
    "best_reserve_for_alpha",
    "build_lifecycle_context",
    "crra_utility",
    "evaluate_allocation",
    "optimize_annuitization",
    "score_lifecycle_path",
    "solve_aew",
    "spending_utility",
]

INFL_REGIME_WEIGHTS: tuple[float, float, float] = (0.25, 0.50, 0.25)
ALPHA_COARSE_STEPS, ALPHA_FINE_STEPS, RESERVE_GRID_STEPS = 20, 10, 5
BISECT_ITERS, AEW_BISECT_ITERS = 14, 14
AEW_MAX_FACTOR, AEW_UPPER_CAP, AEW_LOWER_FLOOR = 3.5, 10.0, 0.005
ZERO_WEALTH_EPS, UTILITY_TOL, AGE_85, MAX_BISECT_HI = 1e-6, 1e-11, 85, 1e12


@dataclass(frozen=True)
class OptimalAnnuitizationResult:
    """Optimal partial annuitization split, equity-blend liquid sleeve, tax cost, AEW gain, and age-85 floor."""

    optimal_annuity_share: float
    optimal_reserve_share: float
    optimal_drawdown_share: float
    liquid_equity_weight: float
    liquid_ce_real_return: float
    upfront_tax_cost_dollars: float
    initial_after_tax_spia_income: float
    initial_after_tax_guaranteed_income: float
    aew_optimal: float
    aew_full_spia: float
    welfare_gain_dollars: float
    guaranteed_floor_share_at_85: float


def _solve_yaari_drawdown(
    ctx: LifecycleContext, drawdown_wealth_gross: float, y_floor: tuple[float, ...]
) -> tuple[list[float], list[float], int | None]:
    """Exact 1D Yaari-Merton Euler optimal after-tax consumption & gross liquid wealth trajectory."""
    n, w_net = len(y_floor), ctx.tax.withdrawal_net_factor
    drawdown_net = drawdown_wealth_gross * w_net
    if drawdown_net <= ZERO_WEALTH_EPS:
        return list(y_floor), [0.0] * n, None
    disc_liq, df_liq, s_tilt = 1.0 + ctx.tax.liquid_ce_real_return, ctx.liq_disc_factors, ctx.s_tilt
    t_up, t_dn, inv_up, inv_dn = ctx.tilts_up, ctx.tilts_down, ctx.inv_g_up, ctx.inv_g_down
    rng = range(n)

    def _pv_needed(mult: float) -> float:
        if mult <= EULER_ZERO_EPS:
            return 0.0
        s_u, s_d, total = mult**inv_up, mult**inv_dn, 0.0
        for t in rng:
            c_t = s_u * t_up[t] if mult * s_tilt[t] >= 1.0 else s_d * t_dn[t]
            if c_t > y_floor[t]:
                total += (c_t - y_floor[t]) * df_liq[t]
        return total

    est_ratio = max(1.0, (drawdown_net / max(ctx.df_sum * ctx.params.target_annual_spending, 1.0)) + 1.0)
    lo, hi = 0.0, max(2.0, est_ratio ** (1.0 / inv_up))
    while _pv_needed(hi) < drawdown_net and hi < MAX_BISECT_HI:
        hi *= 2.0
    for _ in range(BISECT_ITERS):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _pv_needed(mid) < drawdown_net else (lo, mid)

    m0 = 0.5 * (lo + hi)
    s_u, s_d = (m0**inv_up, m0**inv_dn) if m0 > EULER_ZERO_EPS else (0.0, 0.0)
    cons = [max(y_floor[t], s_u * t_up[t] if m0 * s_tilt[t] >= 1.0 else s_d * t_dn[t]) for t in rng]
    bal_gross, b_next_net, disc_half = [0.0] * n, 0.0, disc_liq**-HALF_YEAR
    for t in range(n - 1, -1, -1):
        b_next_net = max(0.0, (cons[t] - y_floor[t]) * disc_half + b_next_net / disc_liq)
        bal_gross[t] = b_next_net / w_net
    return cons, bal_gross, next((t for t in rng if bal_gross[t] <= 1.0), None)


def evaluate_allocation(
    ctx: LifecycleContext, *, alpha: float, reserve_share: float, wealth: float | None = None
) -> PathResult:
    """Evaluate a specific (annuity share, reserve share) allocation after taxes and inflation risk."""
    w, n = ctx.params.wealth if wealth is None else wealth, len(ctx.unit_spia_net)
    spia_flows_net = tuple(alpha * w * v for v in ctx.unit_spia_net)
    reserve_w, drawdown_w = reserve_share * w, max(0.0, (1.0 - alpha - reserve_share) * w)
    res_inc_net = ctx.tax.reserve_real_return * reserve_w * ctx.tax.withdrawal_net_factor
    y_floor = tuple(ctx.ss_flows[t] + spia_flows_net[t] + res_inc_net for t in range(n))
    cons, b_draw, dep_off = _solve_yaari_drawdown(ctx, drawdown_w, y_floor)
    guar_pvs = remaining_guarantee_pvs(
        spia_flows_net, period_certain_years=ctx.params.period_certain_years, real_rate=ctx.params.real_rate
    )
    if alpha > 0.0 and ctx.unit_spia_infl_regimes_net:
        utility, exp_beq = 0.0, 0.0
        for weight, regime_unit in zip(INFL_REGIME_WEIGHTS, ctx.unit_spia_infl_regimes_net, strict=True):
            reg_spia = tuple(alpha * w * v for v in regime_unit)
            reg_cons = [
                max(
                    SUBSISTENCE_MIN,
                    SUBSISTENCE_SS_SHARE * ctx.ss_flows[t],
                    cons[t] + reg_spia[t] - spia_flows_net[t],
                )
                for t in range(n)
            ]
            u_r, b_r = score_lifecycle_path(ctx, reg_cons, b_draw, reserve_w, guar_pvs, reg_spia)
            utility += weight * u_r
            exp_beq += weight * b_r
    else:
        utility, exp_beq = score_lifecycle_path(ctx, cons, b_draw, reserve_w, guar_pvs, spia_flows_net)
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
    """Choose optimal safe liquid reserve share phi in [0, 1 - alpha] for a fixed annuity share alpha."""
    w, max_res = ctx.params.wealth if wealth is None else wealth, max(0.0, 1.0 - alpha)
    best_r, best_res = 0.0, evaluate_allocation(ctx, alpha=alpha, reserve_share=0.0, wealth=w)
    has_ltc = ctx.params.ltc_shock_prob > 0.0 and ctx.params.ltc_shock_cost > 0.0
    if max_res <= ZERO_WEALTH_EPS or (ctx.params.bequest_strength <= 0.0 and not has_ltc):
        return best_r, best_res
    candidates = [max_res * (k / float(RESERVE_GRID_STEPS)) for k in range(1, RESERVE_GRID_STEPS + 1)]
    target_res = (ctx.params.ltc_shock_cost / ctx.tax.withdrawal_net_factor) / w if has_ltc else 0.0
    if 0.0 < target_res < max_res:
        candidates.append(target_res)
    for r_share in candidates:
        res = evaluate_allocation(ctx, alpha=alpha, reserve_share=r_share, wealth=w)
        if res.utility > best_res.utility:
            best_r, best_res = r_share, res
    return best_r, best_res


def solve_aew(ctx: LifecycleContext, *, target_utility: float, baseline_utility: float) -> float:
    """Solve for Annuity Equivalent Wealth lambda s.t. U(alpha=0, diversified; lambda * W) = target_utility."""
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
    allow_liquid_equities: bool = True,
) -> tuple[OptimalAnnuitizationResult, PathResult, PathResult, LifecycleContext]:
    """Find optimal partial annuitization share alpha*, reserve share, and exact after-tax AEW."""
    ctx = build_lifecycle_context(
        params, pricing=pricing, anchors=anchors, allow_liquid_equities=allow_liquid_equities
    )
    base_reserve, base_res = best_reserve_for_alpha(ctx, alpha=0.0)
    best_alpha, best_reserve, best_path = 0.0, base_reserve, base_res
    coarse_alphas = [step / float(ALPHA_COARSE_STEPS) for step in range(ALPHA_COARSE_STEPS + 1)]
    if params.ltc_shock_prob > 0.0 and params.ltc_shock_cost > 0.0:
        ltc_boundary = max(0.0, 1.0 - (params.ltc_shock_cost / ctx.tax.withdrawal_net_factor) / params.wealth)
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
    guar_85 = ctx.ss_flows[idx_85] + best_alpha * params.wealth * ctx.unit_spia_net[idx_85]
    init_spia_net = best_alpha * params.wealth * ctx.unit_spia_net[0]
    opt = OptimalAnnuitizationResult(
        optimal_annuity_share=best_alpha,
        optimal_reserve_share=best_reserve,
        optimal_drawdown_share=max(0.0, 1.0 - best_alpha - best_reserve),
        liquid_equity_weight=ctx.tax.liquid_equity_weight,
        liquid_ce_real_return=ctx.tax.liquid_ce_real_return,
        upfront_tax_cost_dollars=ctx.tax.upfront_tax_rate * best_alpha * params.wealth,
        initial_after_tax_spia_income=init_spia_net,
        initial_after_tax_guaranteed_income=ctx.ss_flows[0] + init_spia_net,
        aew_optimal=aew_opt,
        aew_full_spia=aew_full,
        welfare_gain_dollars=(aew_opt - 1.0) * params.wealth,
        guaranteed_floor_share_at_85=min(1.0, guar_85 / max(best_path.consumption[idx_85], 1.0)),
    )
    return opt, best_path, full_path, ctx
