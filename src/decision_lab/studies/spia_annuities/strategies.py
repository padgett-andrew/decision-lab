"""Pure 4-strategy counterfactual comparison, age trajectory, Annuity Puzzle waterfall, and health sweep."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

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
)
from decision_lab.studies.spia_annuities.mortality import (
    DEFAULT_MORTALITY_ANCHORS,
    MortalityTableAnchors,
    survival_curve,
)

StrategyName = Literal["self_insure_60_40", "tips_ladder", "optimal_partial_spia", "full_spia"]

PORTFOLIO_60_40_EQUITY_PREMIUM = 0.024
PORTFOLIO_60_40_VOL = 0.115
SAFE_WITHDRAWAL_RATE = 0.04
AGE_80 = 80
AGE_85 = 85
AGE_95 = 95
TRAJECTORY_MAX_AGE = 100
OBSERVED_US_SPIA_SHARE = 0.035  # 2022 SCF (Poterba & Solomon 2025): 3.5% of age 65-74 US households
HEALTH_SWEEP_GRID: tuple[float, ...] = tuple(round(0.65 + 0.05 * k, 2) for k in range(20))


@dataclass(frozen=True)
class StrategyOutcome:
    """Deterministic counterfactual comparison metrics for one retirement income strategy."""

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
    """Annual real income and survival trajectory from `purchase_age` through age 100."""

    ages: tuple[int, ...]
    survival_buyer: tuple[float, ...]
    survival_general_pop: tuple[float, ...]
    income_tips_ladder: tuple[float, ...]
    income_optimal_spia: tuple[float, ...]
    income_full_spia: tuple[float, ...]
    income_ss_floor: tuple[float, ...]


@dataclass(frozen=True)
class WaterfallStepResult:
    """One sequential step in the Yaari-to-reality Annuity Puzzle decomposition."""

    step_id: str
    label: str
    friction_added: str
    optimal_annuity_share: float
    delta_share: float
    aew: float
    mwr_buyer: float
    is_empirical_benchmark: bool


@dataclass(frozen=True)
class HealthSweepResult:
    """Columnar MWR, optimal share, AEW, life expectancy, and breakeven across private health multipliers."""

    health_multiplier_grid: tuple[float, ...]
    mwr_buyer: tuple[float, ...]
    optimal_annuity_share: tuple[float, ...]
    aew_optimal: tuple[float, ...]
    life_expectancy: tuple[float, ...]
    breakeven_pv_age: tuple[float, ...]


def _simulate_fixed_real_drawdown(
    ctx: LifecycleContext,
    *,
    initial_withdrawal: float,
    real_return: float,
    max_withdrawal_years: int | None,
) -> PathResult:
    """Evaluate a deterministic fixed-real-spending drawdown path (TIPS ladder or 60/40 CE rule)."""
    n = len(ctx.curve.mid_year_survival)
    bal = ctx.params.wealth
    cons: list[float] = []
    liq: list[float] = []
    shortfall_age: int | None = None
    half_growth = (1.0 + real_return) ** HALF_YEAR

    for t in range(n):
        liq.append(bal)
        allowed = max_withdrawal_years is None or t < max_withdrawal_years
        if allowed and bal > 1.0:
            max_draw = bal * half_growth
            draw = min(initial_withdrawal, max_draw)
            bal = max(0.0, (max_draw - draw) * half_growth)
            if draw < initial_withdrawal - 1.0 and shortfall_age is None:
                shortfall_age = ctx.params.purchase_age + t
        else:
            draw = 0.0
            if shortfall_age is None and max_withdrawal_years is not None and t >= max_withdrawal_years:
                shortfall_age = ctx.params.purchase_age + t
        cons.append(ctx.params.ss_annual_real + draw)

    utility, exp_beq = score_lifecycle_path(ctx, cons, liq, 0.0, (0.0,) * n)
    return PathResult(
        utility=utility,
        consumption=tuple(cons),
        liquid_wealth=tuple(liq),
        expected_bequest=exp_beq,
        depletion_age=shortfall_age,
    )


def evaluate_four_strategies(
    params: SpiaParams,
    *,
    pricing: SpiaPricingResult | None = None,
    anchors: MortalityTableAnchors = DEFAULT_MORTALITY_ANCHORS,
) -> tuple[OptimalAnnuitizationResult, tuple[StrategyOutcome, ...], AgeTrajectory]:
    """Evaluate all 4 canonical counterfactual strategies and age trajectory consistently."""
    pr = price_spia(params, anchors=anchors) if pricing is None else pricing
    opt, opt_path, full_path, ctx = optimize_annuitization(params, pricing=pr, anchors=anchors)
    _, base_res = best_reserve_for_alpha(ctx, alpha=0.0)
    curve_pop = survival_curve(params.purchase_age, params.sex, basis="general_pop", anchors=anchors)

    r_ce_60_40 = (
        params.real_rate + PORTFOLIO_60_40_EQUITY_PREMIUM - 0.5 * params.risk_aversion * (PORTFOLIO_60_40_VOL**2)
    )
    path_60_40 = _simulate_fixed_real_drawdown(
        ctx,
        initial_withdrawal=SAFE_WITHDRAWAL_RATE * params.wealth,
        real_return=r_ce_60_40,
        max_withdrawal_years=None,
    )
    aew_60_40 = solve_aew(ctx, target_utility=path_60_40.utility, baseline_utility=base_res.utility)

    tips_years = params.planning_age - params.purchase_age
    path_tips = _simulate_fixed_real_drawdown(
        ctx,
        initial_withdrawal=pr.tips_ladder_payout_rate * params.wealth,
        real_return=params.real_rate,
        max_withdrawal_years=tips_years,
    )
    aew_tips = solve_aew(ctx, target_utility=path_tips.utility, baseline_utility=base_res.utility)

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
            shortfall_age=path.depletion_age if sid in {"self_insure_60_40", "tips_ladder"} else None,
        )

    strategies = (
        _row("self_insure_60_40", "Self-Insure (60/40, 4% Rule)", 0.0, path_60_40, aew_60_40),
        _row("tips_ladder", f"Safe TIPS Ladder (to Age {params.planning_age})", 0.0, path_tips, aew_tips),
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
        income_optimal_spia=tuple(opt_path.consumption[t] for t in range(n_traj)),
        income_full_spia=tuple(full_path.consumption[t] for t in range(n_traj)),
        income_ss_floor=tuple(params.ss_annual_real for _ in range(n_traj)),
    )
    return opt, strategies, trajectory


def build_puzzle_waterfall(
    *,
    anchors: MortalityTableAnchors = DEFAULT_MORTALITY_ANCHORS,
) -> tuple[WaterfallStepResult, ...]:
    """Decompose the Annuity Puzzle sequentially from Yaari (1965) 100% down to observed U.S. uptake."""
    yaari_anchors = replace(anchors, annuitant_male_qx=anchors.male_qx, annuitant_female_qx=anchors.female_qx)
    base_yaari = SpiaParams(
        purchase_age=65,
        sex="unisex",
        wealth=500_000.0,
        ss_annual_real=0.0,
        real_rate=0.02,
        inflation_rate=0.03,
        insurer_load=0.0,
        cola_mode="real_cpi",
        period_certain_years=0,
        health_multiplier=1.0,
        risk_aversion=3.0,
        bequest_strength=0.0,
        liquidity_shock_share=0.0,
        planning_age=95,
    )

    step_specs = (
        (
            "yaari_benchmark",
            "Yaari (1965) Fair-Annuity World",
            "Actuarially fair inflation-indexed SPIA, no Social Security, no bequest or LTC shock",
            base_yaari,
            yaari_anchors,
        ),
        (
            "plus_social_security",
            "+ Existing Social Security Floor",
            "Adds $28,000/yr real Social Security, slashing the uninsured longevity welfare stake",
            replace(base_yaari, ss_annual_real=28_000.0),
            yaari_anchors,
        ),
        (
            "plus_adverse_selection_load",
            "+ Adverse Selection & 5% Load",
            "SOA 2012 IAM annuitant pricing + 5% insurer load cuts average-buyer MWR to 0.84",
            replace(base_yaari, ss_annual_real=28_000.0, insurer_load=0.05),
            anchors,
        ),
        (
            "plus_nominal_and_bequest",
            "+ Nominal Inflation Risk & Bequest Motive",
            "Standard U.S. fixed nominal SPIA under 3% inflation plus warm-glow bequest preference",
            replace(
                base_yaari,
                ss_annual_real=28_000.0,
                insurer_load=0.05,
                cola_mode="nominal",
                bequest_strength=1.8,
            ),
            anchors,
        ),
        (
            "plus_liquidity_ltc_buffer",
            "+ Uninsured Health / LTC Shock Buffer",
            "Adds 25% late-life uninsured care-shock reserve that irreversible SPIAs cannot liquidate",
            replace(
                base_yaari,
                ss_annual_real=28_000.0,
                insurer_load=0.05,
                cola_mode="nominal",
                bequest_strength=2.2,
                liquidity_shock_share=0.25,
            ),
            anchors,
        ),
    )

    steps: list[WaterfallStepResult] = []
    prev_share = 1.0
    for idx, (sid, label, friction, p_step, step_anchors) in enumerate(step_specs):
        pr = price_spia(p_step, anchors=step_anchors)
        opt, _, _, _ = optimize_annuitization(p_step, pricing=pr, anchors=step_anchors)
        share = opt.optimal_annuity_share
        steps.append(
            WaterfallStepResult(
                step_id=sid,
                label=label,
                friction_added=friction,
                optimal_annuity_share=share,
                delta_share=0.0 if idx == 0 else share - prev_share,
                aew=opt.aew_optimal,
                mwr_buyer=pr.mwr_buyer,
                is_empirical_benchmark=False,
            )
        )
        prev_share = share

    steps.append(
        WaterfallStepResult(
            step_id="observed_market_uptake",
            label="Observed U.S. Market Uptake (2022 SCF)",
            friction_added=(
                "Behavioral residual: framing as gamble vs. insurance and loss aversion (3.5% ownership)"
            ),
            optimal_annuity_share=OBSERVED_US_SPIA_SHARE,
            delta_share=OBSERVED_US_SPIA_SHARE - prev_share,
            aew=1.0,
            mwr_buyer=steps[-1].mwr_buyer,
            is_empirical_benchmark=True,
        )
    )
    return tuple(steps)


def build_health_sweep(
    params: SpiaParams,
    *,
    grid: tuple[float, ...] = HEALTH_SWEEP_GRID,
    anchors: MortalityTableAnchors = DEFAULT_MORTALITY_ANCHORS,
) -> HealthSweepResult:
    """Sweep private health multiplier across [0.65, 1.60] to trace MWR, optimal share, and AEW."""
    mwr_vals: list[float] = []
    share_vals: list[float] = []
    aew_vals: list[float] = []
    le_vals: list[float] = []
    be_vals: list[float] = []
    for mult in grid:
        p_h = replace(params, health_multiplier=mult)
        pr = price_spia(p_h, anchors=anchors)
        opt, _, _, _ = optimize_annuitization(p_h, pricing=pr, anchors=anchors, compute_full_aew=False)
        mwr_vals.append(pr.mwr_buyer)
        share_vals.append(opt.optimal_annuity_share)
        aew_vals.append(opt.aew_optimal)
        le_vals.append(pr.life_expectancy_buyer)
        be_vals.append(pr.breakeven_pv_age)
    return HealthSweepResult(
        health_multiplier_grid=grid,
        mwr_buyer=tuple(mwr_vals),
        optimal_annuity_share=tuple(share_vals),
        aew_optimal=tuple(aew_vals),
        life_expectancy=tuple(le_vals),
        breakeven_pv_age=tuple(be_vals),
    )
