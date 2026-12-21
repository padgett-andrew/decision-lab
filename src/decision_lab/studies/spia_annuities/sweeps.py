"""Pure Annuity Puzzle waterfall decomposition and wide [0.25, 3.50] private-health sweep."""

from __future__ import annotations

from dataclasses import dataclass, replace

from decision_lab.studies.spia_annuities.lifecycle import optimize_annuitization
from decision_lab.studies.spia_annuities.models import SpiaParams, price_spia
from decision_lab.studies.spia_annuities.mortality import (
    DEFAULT_MORTALITY_ANCHORS,
    MortalityTableAnchors,
)

OBSERVED_US_SPIA_SHARE = 0.035  # 2022 SCF (Poterba & Solomon 2025): 3.5% of age 65-74 US households
HEALTH_SWEEP_GRID: tuple[float, ...] = (
    0.25,
    0.30,
    0.36,
    0.43,
    0.52,
    0.62,
    0.74,
    0.87,
    1.00,
    1.18,
    1.40,
    1.67,
    2.00,
    2.45,
    3.00,
    3.50,
)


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
        target_annual_spending=52_000.0,
        ss_annual_real=0.0,
        ss_start_age=65,
        real_rate=0.02,
        inflation_rate=0.03,
        insurer_load=0.0,
        cola_mode="real_cpi",
        period_certain_years=0,
        health_multiplier=1.0,
        risk_aversion=3.0,
        bequest_strength=0.0,
        ltc_shock_prob=0.0,
        ltc_shock_cost=0.0,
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
                bequest_strength=1.0,
            ),
            anchors,
        ),
        (
            "plus_liquidity_ltc_buffer",
            "+ Uninsured Health / LTC Shock Buffer",
            "Adds 56% late-life care risk ($250k bill per HHS ASPE) that irreversible SPIAs cannot liquidate",
            replace(
                base_yaari,
                ss_annual_real=28_000.0,
                insurer_load=0.05,
                cola_mode="nominal",
                bequest_strength=1.8,
                ltc_shock_prob=0.56,
                ltc_shock_cost=250_000.0,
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
    """Sweep private health multiplier across [0.25, 3.50] to trace MWR, optimal share, and AEW."""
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
