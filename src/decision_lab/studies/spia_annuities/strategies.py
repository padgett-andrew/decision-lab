"""Pure 5-strategy after-tax counterfactual comparison and age trajectory for Study 03."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from decision_lab.studies.spia_annuities.bridge import (
    BRIDGE_GROWTH_PREMIUM,
    BRIDGE_GROWTH_VOL,
)
from decision_lab.studies.spia_annuities.lifecycle import (
    LifecycleContext,
    OptimalAnnuitizationResult,
    PathResult,
    best_reserve_for_alpha,
    optimize_annuitization,
    score_lifecycle_path,
    solve_aew,
)
from decision_lab.studies.spia_annuities.models import (
    HALF_YEAR,
    SpiaParams,
    SpiaPricingResult,
    price_spia,
    tips_ladder_pv_factor,
)
from decision_lab.studies.spia_annuities.mortality import (
    DEFAULT_MORTALITY_ANCHORS,
    MortalityTableAnchors,
    survival_curve,
)
from decision_lab.studies.spia_annuities.tax import (
    EQUITY_100_PREMIUM,
    EQUITY_100_VOL,
    PORTFOLIO_60_40_EQUITY_PREMIUM,
    PORTFOLIO_60_40_VOL,
    RISK_NEUTRAL_EPS,
    merton_after_tax_ce_return,
    portfolio_tax_drag,
)
from decision_lab.studies.spia_annuities.utility import PathScoreInput

StrategyName = Literal[
    "equities_100",
    "self_insure_60_40",
    "pre_ss_bridge",
    "tips_ladder",
    "optimal_partial_spia",
    "full_spia",
]

EQUITY_WEIGHT_100 = 1.0
EQUITY_WEIGHT_60_40 = 0.60
BRIDGE_GROWTH_EQUITY_WEIGHT = 0.80
MIN_AMORT_HORIZON = 10
MIN_CE_RETURN = -0.90
MIN_HALF_GROWTH = 0.30
AGE_80, AGE_85, AGE_95, TRAJECTORY_MAX_AGE = 80, 85, 95, 100


@dataclass(frozen=True)
class StrategyOutcome:
    """Deterministic after-tax counterfactual comparison metrics for one retirement income strategy."""

    strategy_id: StrategyName
    label: str
    annuity_share: float
    initial_annual_real_income: float
    income_at_85_real: float
    income_at_95_real: float
    expected_real_bequest: float
    liquidity_at_age_80: float
    aew: float
    shortfall_age: int | None


@dataclass(frozen=True)
class AgeTrajectory:
    """Annual after-tax real income and survival trajectory from `purchase_age` through age 100."""

    ages: tuple[int, ...]
    survival_buyer: tuple[float, ...]
    survival_general_pop: tuple[float, ...]
    income_tips_ladder: tuple[float, ...]
    income_pre_ss_bridge: tuple[float, ...] | None
    income_optimal_spia: tuple[float, ...]
    income_full_spia: tuple[float, ...]
    income_ss_floor: tuple[float, ...]


def _simulate_target_portfolio(
    ctx: LifecycleContext,
    *,
    equity_premium: float,
    volatility: float,
    equity_weight: float,
) -> PathResult:
    """Simulate a risky multi-account portfolio funding `target_annual_spending - ss_flows[t]` after taxes."""
    p, base_liq = ctx.params, ctx.portfolio_tax.base_liquid
    w_net = base_liq.withdrawal_net_factor
    n = len(ctx.curve.mid_year_survival)
    drag = base_liq.taxable_after_tax_weight * portfolio_tax_drag(
        account_type="taxable",
        equity_weight=equity_weight,
        real_rate=p.real_rate,
        marginal_tax_rate=p.marginal_tax_rate,
    )
    r_ce = merton_after_tax_ce_return(p.real_rate, p.risk_aversion, equity_premium, volatility, tax_drag=drag)
    half_growth = (1.0 + r_ce) ** HALF_YEAR if r_ce > MIN_CE_RETURN else MIN_HALF_GROWTH
    bal = p.wealth
    cons: list[float] = []
    liq: list[float] = []
    shortfall_age: int | None = None

    for t in range(n):
        liq.append(bal)
        gap_net = max(0.0, p.target_annual_spending - ctx.ss_flows[t])
        if p.risk_aversion >= RISK_NEUTRAL_EPS:
            rem_years = max(MIN_AMORT_HORIZON, p.planning_age - (p.purchase_age + t))
            want_net = max(gap_net, (bal * w_net) / tips_ladder_pv_factor(rem_years, max(0.0, r_ce)))
        else:
            want_net = gap_net
        want_gross = want_net / w_net
        if bal > 1.0:
            max_draw = bal * half_growth
            draw_gross = min(want_gross, max_draw)
            bal = max(0.0, (max_draw - draw_gross) * half_growth)
        else:
            draw_gross = 0.0
        draw_net = draw_gross * w_net
        if draw_net < gap_net - 1.0 and shortfall_age is None:
            shortfall_age = p.purchase_age + t
        cons.append(ctx.ss_flows[t] + draw_net)

    utility, exp_beq = score_lifecycle_path(ctx, PathScoreInput(cons, liq, 0.0, (0.0,) * n, base_liq))
    return PathResult(
        utility=utility,
        consumption=tuple(cons),
        liquid_wealth=tuple(liq),
        expected_bequest=exp_beq,
        depletion_age=shortfall_age,
    )


def _simulate_tips_ladder(ctx: LifecycleContext) -> PathResult:
    """Simulate a level-after-tax-income riskless TIPS ladder spanning `[purchase_age, planning_age)`."""
    p, base_liq = ctx.params, ctx.portfolio_tax.base_liquid
    w_net, r_res = base_liq.withdrawal_net_factor, base_liq.reserve_real_return
    n = len(ctx.curve.mid_year_survival)
    tips_years = p.planning_age - p.purchase_age
    bridge_years = max(0, min(tips_years, p.ss_start_age - p.purchase_age))
    pv_all = tips_ladder_pv_factor(tips_years, r_res)
    pv_bridge = tips_ladder_pv_factor(bridge_years, r_res) if bridge_years > 0 else 0.0
    w_after = p.wealth * w_net
    c_level = (w_after + p.ss_annual_real * (pv_all - pv_bridge)) / pv_all

    bal = p.wealth
    cons: list[float] = []
    liq: list[float] = []
    shortfall_age: int | None = None
    half_growth = (1.0 + r_res) ** HALF_YEAR

    for t in range(n):
        liq.append(bal)
        if t < tips_years and bal > 1.0:
            if c_level >= p.ss_annual_real or bridge_years == 0:
                want_net = max(0.0, c_level - ctx.ss_flows[t])
            else:
                want_net = w_after / pv_bridge if t < bridge_years else 0.0
            want_gross = want_net / w_net
            max_draw = bal * half_growth
            draw_gross = min(want_gross, max_draw)
            bal = max(0.0, (max_draw - draw_gross) * half_growth)
            if draw_gross * w_net < want_net - 1.0 and shortfall_age is None:
                shortfall_age = p.purchase_age + t
        else:
            draw_gross = 0.0
            if shortfall_age is None and t >= tips_years:
                shortfall_age = p.purchase_age + t
        cons.append(ctx.ss_flows[t] + draw_gross * w_net)

    utility, exp_beq = score_lifecycle_path(ctx, PathScoreInput(cons, liq, 0.0, (0.0,) * n, base_liq))
    return PathResult(
        utility=utility,
        consumption=tuple(cons),
        liquid_wealth=tuple(liq),
        expected_bequest=exp_beq,
        depletion_age=shortfall_age,
    )


def _simulate_pre_ss_bridge(ctx: LifecycleContext) -> PathResult:
    """Simulate a dedicated TIPS bridge covering pre-SS years plus an 80/20 growth sleeve after taxes."""
    p, base_liq = ctx.params, ctx.portfolio_tax.base_liquid
    w_net, r_res = base_liq.withdrawal_net_factor, base_liq.reserve_real_return
    n = len(ctx.curve.mid_year_survival)
    bridge_years = max(1, p.ss_start_age - p.purchase_age)
    pv_bridge = tips_ladder_pv_factor(bridge_years, r_res)
    bridge_annual_net = (
        min(p.target_annual_spending, p.ss_annual_real) if p.ss_annual_real > 0.0 else p.target_annual_spending
    )
    bridge_bal = min(p.wealth, (bridge_annual_net / w_net) * pv_bridge)
    bridge_pay_gross = bridge_bal / pv_bridge
    growth_bal = max(0.0, p.wealth - bridge_bal)

    growth_drag = base_liq.taxable_after_tax_weight * portfolio_tax_drag(
        account_type="taxable",
        equity_weight=BRIDGE_GROWTH_EQUITY_WEIGHT,
        real_rate=p.real_rate,
        marginal_tax_rate=p.marginal_tax_rate,
    )
    r_ce_g = merton_after_tax_ce_return(
        p.real_rate, p.risk_aversion, BRIDGE_GROWTH_PREMIUM, BRIDGE_GROWTH_VOL, tax_drag=growth_drag
    )
    hg_tips = (1.0 + r_res) ** HALF_YEAR
    hg_growth = (1.0 + r_ce_g) ** HALF_YEAR if r_ce_g > MIN_CE_RETURN else MIN_HALF_GROWTH
    cons: list[float] = []
    liq: list[float] = []
    shortfall_age: int | None = None

    for t in range(n):
        liq.append(bridge_bal + growth_bal)
        if t < bridge_years and bridge_bal > 1.0:
            max_b = bridge_bal * hg_tips
            draw_b = min(bridge_pay_gross, max_b)
            bridge_bal = max(0.0, (max_b - draw_b) * hg_tips)
        else:
            draw_b = 0.0

        gap_g_net = max(0.0, p.target_annual_spending - ctx.ss_flows[t] - draw_b * w_net)
        if p.risk_aversion >= RISK_NEUTRAL_EPS:
            rem_years = max(MIN_AMORT_HORIZON, p.planning_age - (p.purchase_age + t))
            want_g_net = max(gap_g_net, (growth_bal * w_net) / tips_ladder_pv_factor(rem_years, max(0.0, r_ce_g)))
        else:
            want_g_net = gap_g_net
        want_g_gross = want_g_net / w_net

        if growth_bal > 1.0:
            max_g = growth_bal * hg_growth
            draw_g = min(want_g_gross, max_g)
            growth_bal = max(0.0, (max_g - draw_g) * hg_growth)
        else:
            draw_g = 0.0

        total_inc = ctx.ss_flows[t] + (draw_b + draw_g) * w_net
        if total_inc < p.target_annual_spending - 1.0 and shortfall_age is None:
            shortfall_age = p.purchase_age + t
        cons.append(total_inc)

    utility, exp_beq = score_lifecycle_path(ctx, PathScoreInput(cons, liq, 0.0, (0.0,) * n, base_liq))
    return PathResult(
        utility=utility,
        consumption=tuple(cons),
        liquid_wealth=tuple(liq),
        expected_bequest=exp_beq,
        depletion_age=shortfall_age,
    )


def evaluate_strategies(
    params: SpiaParams,
    *,
    pricing: SpiaPricingResult | None = None,
    anchors: MortalityTableAnchors = DEFAULT_MORTALITY_ANCHORS,
) -> tuple[OptimalAnnuitizationResult, tuple[StrategyOutcome, ...], AgeTrajectory]:
    """Evaluate all 5 canonical after-tax counterfactual strategies and age trajectory consistently."""
    pr = price_spia(params, anchors=anchors) if pricing is None else pricing
    opt, opt_path, full_path, ctx = optimize_annuitization(params, pricing=pr, anchors=anchors)
    _, base_res = best_reserve_for_alpha(ctx, alpha=0.0)
    curve_pop = survival_curve(params.purchase_age, params.sex, basis="general_pop", anchors=anchors)

    path_eq = _simulate_target_portfolio(
        ctx, equity_premium=EQUITY_100_PREMIUM, volatility=EQUITY_100_VOL, equity_weight=EQUITY_WEIGHT_100
    )
    aew_eq = solve_aew(ctx, target_utility=path_eq.utility, baseline_utility=base_res.utility)

    path_60 = _simulate_target_portfolio(
        ctx,
        equity_premium=PORTFOLIO_60_40_EQUITY_PREMIUM,
        volatility=PORTFOLIO_60_40_VOL,
        equity_weight=EQUITY_WEIGHT_60_40,
    )
    aew_60 = solve_aew(ctx, target_utility=path_60.utility, baseline_utility=base_res.utility)

    path_tips = _simulate_tips_ladder(ctx)
    aew_tips = solve_aew(ctx, target_utility=path_tips.utility, baseline_utility=base_res.utility)

    has_bridge = params.purchase_age < params.ss_start_age and params.ss_annual_real > 0.0
    path_bridge = _simulate_pre_ss_bridge(ctx) if has_bridge else None
    aew_bridge = (
        solve_aew(ctx, target_utility=path_bridge.utility, baseline_utility=base_res.utility)
        if path_bridge is not None
        else None
    )

    n = len(ctx.curve.mid_year_survival)
    idx_80 = max(0, min(n - 1, AGE_80 - params.purchase_age))
    idx_85 = max(0, min(n - 1, AGE_85 - params.purchase_age))
    idx_95 = max(0, min(n - 1, AGE_95 - params.purchase_age))

    def _row(sid: StrategyName, label: str, share: float, path: PathResult, aew_val: float) -> StrategyOutcome:
        return StrategyOutcome(
            strategy_id=sid,
            label=label,
            annuity_share=share,
            initial_annual_real_income=path.consumption[0],
            income_at_85_real=path.consumption[idx_85],
            income_at_95_real=path.consumption[idx_95],
            expected_real_bequest=path.expected_bequest,
            liquidity_at_age_80=path.liquid_wealth[idx_80],
            aew=aew_val,
            shortfall_age=path.depletion_age if sid not in {"optimal_partial_spia", "full_spia"} else None,
        )

    mid_row = (
        _row(
            "pre_ss_bridge",
            f"Pre-SS Bridge ({params.purchase_age}→{params.ss_start_age}) + Equities",
            0.0,
            path_bridge,
            aew_bridge,
        )
        if path_bridge is not None and aew_bridge is not None
        else _row("tips_ladder", f"Safe TIPS Ladder (to Age {params.planning_age})", 0.0, path_tips, aew_tips)
    )
    strategies = (
        _row("equities_100", "100% Equities", 0.0, path_eq, aew_eq),
        _row("self_insure_60_40", "60/40 Portfolio", 0.0, path_60, aew_60),
        mid_row,
        _row(
            "optimal_partial_spia",
            f"Optimal Partial Annuity ({round(opt.optimal_annuity_share * 100):.0f}%)",
            opt.optimal_annuity_share,
            opt_path,
            opt.aew_optimal,
        ),
        _row("full_spia", "Full Annuity (100% SPIA)", 1.0, full_path, opt.aew_full_spia),
    )

    end_age = min(TRAJECTORY_MAX_AGE, params.purchase_age + n - 1)
    n_traj = end_age - params.purchase_age + 1
    trajectory = AgeTrajectory(
        ages=tuple(params.purchase_age + t for t in range(n_traj)),
        survival_buyer=tuple(ctx.curve.survival[t] for t in range(n_traj)),
        survival_general_pop=tuple(curve_pop.survival[t] for t in range(n_traj)),
        income_tips_ladder=tuple(path_tips.consumption[t] for t in range(n_traj)),
        income_pre_ss_bridge=(
            tuple(path_bridge.consumption[t] for t in range(n_traj)) if path_bridge is not None else None
        ),
        income_optimal_spia=tuple(opt_path.consumption[t] for t in range(n_traj)),
        income_full_spia=tuple(full_path.consumption[t] for t in range(n_traj)),
        income_ss_floor=tuple(ctx.ss_flows[t] for t in range(n_traj)),
    )
    return opt, strategies, trajectory
