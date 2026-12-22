"""Pure Annuity Puzzle waterfall, wide [0.25, 3.50] health sweep, and 3-account asset-location comparison."""

from __future__ import annotations

from dataclasses import dataclass, replace

from decision_lab.studies.spia_annuities.citations import ASSET_LOCATION_CITATIONS
from decision_lab.studies.spia_annuities.lifecycle import optimize_annuitization
from decision_lab.studies.spia_annuities.models import SpiaParams, price_spia, with_single_account
from decision_lab.studies.spia_annuities.mortality import (
    DEFAULT_MORTALITY_ANCHORS,
    MortalityTableAnchors,
)
from decision_lab.studies.spia_annuities.tax import (
    QLAC_LIMIT_2026,
    QLAC_LIMIT_2027,
    RMD_START_AGE,
    UNIT_PREMIUM,
    AccountType,
    ltcg_tax_rate,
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


@dataclass(frozen=True)
class AssetLocationAccountResult:
    """Side-by-side SPIA after-tax economics for one retirement account type."""

    account_type: AccountType
    label: str
    priority_rank: int
    priority_verdict: str
    upfront_tax_rate: float
    upfront_tax_per_100k: float
    upfront_tax_cost_dollars: float
    exclusion_ratio: float
    basis_recovery_years: int
    after_tax_mwr_buyer: float
    optimal_annuity_share: float
    optimal_reserve_share: float
    optimal_drawdown_share: float
    aew_optimal: float
    aew_full_spia: float
    initial_after_tax_guaranteed_income: float
    expected_after_tax_bequest: float
    tax_treatment_summary: str
    asset_location_note: str


@dataclass(frozen=True)
class AssetLocationComparisonResult:
    """Exact comparison of Traditional IRA, Taxable brokerage, and Roth IRA for the same retiree."""

    preset_id: str
    marginal_tax_rate: float
    ltcg_rate: float
    embedded_gain_share: float
    qlac_limit_2026: float
    qlac_limit_2027: float
    rmd_start_age: int
    accounts: tuple[AssetLocationAccountResult, ...]
    citation_ids: tuple[str, ...]


def build_puzzle_waterfall(
    *,
    anchors: MortalityTableAnchors = DEFAULT_MORTALITY_ANCHORS,
) -> tuple[WaterfallStepResult, ...]:
    """Decompose the Annuity Puzzle sequentially from Yaari (1965) 100% down to observed U.S. uptake."""
    yaari_anchors = replace(anchors, annuitant_male_qx=anchors.male_qx, annuitant_female_qx=anchors.female_qx)
    base_yaari = SpiaParams(
        purchase_age=65,
        sex="unisex",
        traditional_balance=500_000.0,
        taxable_balance=0.0,
        roth_balance=0.0,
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
        marginal_tax_rate=0.22,
    )

    step_specs: tuple[tuple[str, str, str, SpiaParams, MortalityTableAnchors, bool], ...] = (
        (
            "yaari_benchmark",
            "Yaari (1965) Fair-Annuity World",
            "Actuarially fair real SPIA vs. riskless bonds only; no Social Security, bequest, or care shock",
            base_yaari,
            yaari_anchors,
            False,
        ),
        (
            "plus_social_security",
            "+ Existing Social Security Floor",
            "Adds $28,000/yr real Social Security, slashing the uninsured longevity welfare stake",
            replace(base_yaari, ss_annual_real=28_000.0),
            yaari_anchors,
            False,
        ),
        (
            "plus_adverse_selection_load",
            "+ Adverse Selection & 5% Load",
            "SOA 2012 IAM annuitant pricing + 5% insurer load cuts average-buyer MWR to 0.84",
            replace(base_yaari, ss_annual_real=28_000.0, insurer_load=0.05),
            anchors,
            False,
        ),
        (
            "plus_equity_access",
            "+ Liquid Stock-Bond Portfolio Access",
            "Inkmann et al. (2011): investing liquid savings in a 59/41 stock-bond mix slashes annuity demand",
            replace(base_yaari, ss_annual_real=28_000.0, insurer_load=0.05),
            anchors,
            True,
        ),
        (
            "plus_liquidity_ltc_buffer",
            "+ Uninsured Health / LTC Care Buffer",
            "Adds 56% late-life care risk ($200k bill per HHS ASPE) that irreversible SPIAs cannot liquidate",
            replace(
                base_yaari,
                ss_annual_real=28_000.0,
                insurer_load=0.05,
                ltc_shock_prob=0.56,
                ltc_shock_cost=200_000.0,
            ),
            anchors,
            True,
        ),
        (
            "plus_nominal_and_bequest",
            "+ Fixed Nominal Inflation & Bequest Motive",
            "Standard U.S. fixed nominal SPIA under 3% inflation plus warm-glow estate preference",
            replace(
                base_yaari,
                ss_annual_real=28_000.0,
                insurer_load=0.05,
                cola_mode="nominal",
                bequest_strength=1.2,
                ltc_shock_prob=0.56,
                ltc_shock_cost=200_000.0,
            ),
            anchors,
            True,
        ),
    )

    steps: list[WaterfallStepResult] = []
    prev_share = 1.0
    for idx, (sid, label, friction, p_step, step_anchors, allow_eq) in enumerate(step_specs):
        pr = price_spia(p_step, anchors=step_anchors)
        opt, _, _, _ = optimize_annuitization(
            p_step, pricing=pr, anchors=step_anchors, allow_liquid_equities=allow_eq
        )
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


def build_asset_location_comparison(
    base_params: SpiaParams,
    *,
    preset_id: str = "healthy_retiree_65",
    anchors: MortalityTableAnchors = DEFAULT_MORTALITY_ANCHORS,
) -> AssetLocationComparisonResult:
    """Compare Traditional IRA, Taxable brokerage (40% gain), and Roth IRA for the exact same retiree."""
    account_specs: tuple[tuple[AccountType, str, int, str, str], ...] = (
        (
            "traditional_ira",
            "Traditional IRA / 401(k)",
            1,
            "Best home for a fixed annuity",
            "$0 upfront tax to swap pre-tax bonds into a SPIA; satisfies age-73 RMDs (§1.401(a)(9)-6), "
            "avoids 3.8% NIIT, and allows $210k (2026) / $220k (2027) QLAC deferral to age 85.",
        ),
        (
            "taxable",
            "Taxable Brokerage (40% Gain)",
            2,
            "Avoid selling appreciated stock",
            "Selling appreciated shares triggers 6% upfront LTCG tax, forfeits §1014 basis step-up at "
            "death, and taxes earnings as ordinary income once the §72(b) exclusion ratio ends.",
        ),
        (
            "roth_ira",
            "Roth IRA",
            3,
            "Usually better kept in equities",
            "Zero lifetime RMDs (§408A(c)(4)), QLAC-ineligible, and tax-free compounding for life plus "
            "10 years for heirs; fund fixed annuities from Traditional pre-tax funds first.",
        ),
    )
    rows: list[AssetLocationAccountResult] = []
    for acct, label, rank, verdict, note in account_specs:
        p_acct = with_single_account(base_params, acct)
        pr = price_spia(p_acct, anchors=anchors)
        opt, opt_path, _, _ = optimize_annuitization(p_acct, pricing=pr, anchors=anchors)
        rows.append(
            AssetLocationAccountResult(
                account_type=acct,
                label=label,
                priority_rank=rank,
                priority_verdict=verdict,
                upfront_tax_rate=pr.upfront_tax_rate,
                upfront_tax_per_100k=pr.upfront_tax_rate * UNIT_PREMIUM,
                upfront_tax_cost_dollars=opt.upfront_tax_cost_dollars,
                exclusion_ratio=pr.exclusion_ratio,
                basis_recovery_years=pr.basis_recovery_years,
                after_tax_mwr_buyer=pr.after_tax_mwr_buyer,
                optimal_annuity_share=opt.optimal_annuity_share,
                optimal_reserve_share=opt.optimal_reserve_share,
                optimal_drawdown_share=opt.optimal_drawdown_share,
                aew_optimal=opt.aew_optimal,
                aew_full_spia=opt.aew_full_spia,
                initial_after_tax_guaranteed_income=opt.initial_after_tax_guaranteed_income,
                expected_after_tax_bequest=opt_path.expected_bequest,
                tax_treatment_summary=pr.tax_summary_note,
                asset_location_note=note,
            )
        )
    return AssetLocationComparisonResult(
        preset_id=preset_id,
        marginal_tax_rate=base_params.marginal_tax_rate,
        ltcg_rate=ltcg_tax_rate(base_params.marginal_tax_rate),
        embedded_gain_share=base_params.embedded_gain_share,
        qlac_limit_2026=QLAC_LIMIT_2026,
        qlac_limit_2027=QLAC_LIMIT_2027,
        rmd_start_age=RMD_START_AGE,
        accounts=tuple(rows),
        citation_ids=tuple(c.id for c in ASSET_LOCATION_CITATIONS),
    )
