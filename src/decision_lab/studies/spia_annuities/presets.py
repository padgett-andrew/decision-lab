"""Seven canonical empirical benchmark presets for Study 03 (SPIAs & The Annuity Puzzle)."""

from __future__ import annotations

from dataclasses import dataclass

from decision_lab.studies.spia_annuities.citations import (
    AGARWAL_ET_AL_2009,
    ALL_CITATIONS,
    BLANCHETT_FINKE_2024,
    BROWN_2007,
    CARESCOUT_COST_OF_CARE_2025,
    DAVIDOFF_BROWN_DIAMOND_2005,
    FINKELSTEIN_POTERBA_2002,
    FINKELSTEIN_POTERBA_2004,
    GRUBER_MIT_14_41,
    HHS_ASPE_LTSS_2022,
    IRS_PUB_939,
    METHODOLOGY_CITATIONS,
    MITCHELL_ET_AL_1999,
    POTERBA_SOLOMON_2025,
    SOA_2012_IAM,
    SSA_DRC_RULES,
    SSA_LIFE_TABLE_2023,
    SSA_MAX_BENEFIT_2026,
    YAARI_1965,
    Citation,
)
from decision_lab.studies.spia_annuities.models import SpiaParams

__all__ = [
    "ALL_CITATIONS",
    "Citation",
    "METHODOLOGY_CITATIONS",
    "PRESETS",
    "PRESETS_BY_ID",
    "SpiaPreset",
    "get_preset",
]


@dataclass(frozen=True)
class SpiaPreset:
    """Canonical retirement annuity decision scenario with verified primary-source citations."""

    id: str
    name: str
    short_name: str
    tagline: str
    summary: str
    parameters: SpiaParams
    citations: tuple[Citation, ...]


PRESETS: tuple[SpiaPreset, ...] = (
    SpiaPreset(
        id="healthy_retiree_65",
        name="Healthy 65-Year-Old Retiree (Baseline)",
        short_name="Healthy 65",
        tagline=(
            "Above-average longevity neutralizes adverse selection, making a 79% partial "
            "annuity worth +16.3% wealth while reserving a $125k care buffer."
        ),
        summary=(
            "A healthy 65-year-old retiree (0.72x general-population mortality, matching voluntary "
            "annuitant longevity) with $500,000 in savings, $52,000/yr projected spending, and a "
            "$28,000/yr real Social Security floor faces an inflation-indexed SPIA paying 5.42% real "
            "vs. 4.42% from a 30-year TIPS ladder (+100 bps mortality credit). Private health lifts "
            "personal Money's Worth Ratio from 0.840 to 0.931, making a 79% partial annuity optimal "
            "while keeping liquid savings ready for a 56% late-life care shock ($125,000)."
        ),
        parameters=SpiaParams(
            purchase_age=65,
            sex="unisex",
            wealth=500_000.0,
            target_annual_spending=52_000.0,
            ss_annual_real=28_000.0,
            ss_start_age=65,
            real_rate=0.02,
            inflation_rate=0.0225,
            insurer_load=0.05,
            cola_mode="real_cpi",
            period_certain_years=0,
            health_multiplier=0.72,
            risk_aversion=3.0,
            bequest_strength=0.6,
            ltc_shock_prob=0.56,
            ltc_shock_cost=125_000.0,
            planning_age=95,
        ),
        citations=(
            YAARI_1965,
            MITCHELL_ET_AL_1999,
            POTERBA_SOLOMON_2025,
            SSA_LIFE_TABLE_2023,
            SOA_2012_IAM,
            HHS_ASPE_LTSS_2022,
        ),
    ),
    SpiaPreset(
        id="early_retiree_50",
        name="Early Retiree (Age 50, SS at 70)",
        short_name="Early retiree 50",
        tagline=(
            "Bridging ages 50–70 with a $528k TIPS ladder plus equities beats buying an "
            "irreversible age-50 annuity (+22.8% vs. +7.8% wealth-equivalent)."
        ),
        summary=(
            "Retiring at 50 with $2.2M net worth, $88,000/yr target spending (4.0% initial draw), "
            "and $32,000/yr Social Security starting at 70 creates a 20-year pre-SS income gap. "
            "A period-certain bridge SPIA carries zero mortality credits, and even a hypothetical "
            "temporary life annuity from 50 to 70 adds only +20 bps of gross mortality credit "
            "(wiped out by a 5% load). Setting aside $528k in a flexible TIPS bridge while letting "
            "$1.67M compound in equities beats locking capital into an age-50 SPIA."
        ),
        parameters=SpiaParams(
            purchase_age=50,
            sex="unisex",
            wealth=2_200_000.0,
            target_annual_spending=88_000.0,
            ss_annual_real=32_000.0,
            ss_start_age=70,
            real_rate=0.02,
            inflation_rate=0.0225,
            insurer_load=0.05,
            cola_mode="real_cpi",
            period_certain_years=0,
            health_multiplier=0.80,
            risk_aversion=2.5,
            bequest_strength=0.8,
            ltc_shock_prob=0.56,
            ltc_shock_cost=150_000.0,
            planning_age=95,
        ),
        citations=(
            SSA_LIFE_TABLE_2023,
            SOA_2012_IAM,
            IRS_PUB_939,
            HHS_ASPE_LTSS_2022,
            BLANCHETT_FINKE_2024,
            AGARWAL_ET_AL_2009,
        ),
    ),
    SpiaPreset(
        id="social_security_bridge",
        name="Social Security 67→70 Bridge (Public SPIA)",
        short_name="SS Bridge",
        tagline="Delaying Social Security to 70 buys +8%/yr real CPI-indexed income at an 8.24% bridge yield.",
        summary=(
            "For retirees born in 1960 or later (FRA 67), bridging three years of foregone benefits "
            "(ages 67–69) via a TIPS ladder costs ~2.91x PIA and permanently raises real CPI-indexed "
            "Social Security by +24% ($37,200/yr on a $30,000 PIA)—an implied 8.24% real payout on "
            "age-67 bridge capital (7.76% immediate at 70) vs. 6.39% from a private age-70 real SPIA. "
            "With a $56,000/yr spending target and SS starting at 70, mandatory universal pooling "
            "crowds out part of the need for private annuitization."
        ),
        parameters=SpiaParams(
            purchase_age=67,
            sex="unisex",
            wealth=500_000.0,
            target_annual_spending=56_000.0,
            ss_annual_real=37_200.0,
            ss_start_age=70,
            real_rate=0.02,
            inflation_rate=0.0225,
            insurer_load=0.05,
            cola_mode="real_cpi",
            period_certain_years=0,
            health_multiplier=0.80,
            risk_aversion=3.0,
            bequest_strength=0.8,
            ltc_shock_prob=0.56,
            ltc_shock_cost=125_000.0,
            planning_age=95,
        ),
        citations=(
            SSA_DRC_RULES,
            SSA_MAX_BENEFIT_2026,
            GRUBER_MIT_14_41,
            MITCHELL_ET_AL_1999,
            SSA_LIFE_TABLE_2023,
        ),
    ),
    SpiaPreset(
        id="adverse_selection_avg",
        name="Average-Health Male Facing Adverse Selection",
        short_name="Adverse Selection",
        tagline="SOA annuitant pricing plus 5% load cuts an average buyer's Money's Worth Ratio to 0.83.",
        summary=(
            "Because voluntary annuity buyers live ~3.3 years longer than the average 65-year-old "
            "American man (SOA 2012 IAM Basic e_65 = 21.45 vs. SSA 2023 e_65 = 18.11), insurers must "
            "price for the healthier pool. That adverse-selection wedge (-10.8 percentage points) plus "
            "a 5% insurer load drops a typical male retiree's nominal SPIA Money's Worth Ratio to "
            "0.830—leaving a liquid 60/40 portfolio ahead of annuitization while making 100% SPIA "
            "severely value-destructive under a 56% late-life care shock."
        ),
        parameters=SpiaParams(
            purchase_age=65,
            sex="male",
            wealth=500_000.0,
            target_annual_spending=50_000.0,
            ss_annual_real=28_000.0,
            ss_start_age=65,
            real_rate=0.02,
            inflation_rate=0.0225,
            insurer_load=0.05,
            cola_mode="nominal",
            period_certain_years=0,
            health_multiplier=1.05,
            risk_aversion=3.0,
            bequest_strength=1.5,
            ltc_shock_prob=0.56,
            ltc_shock_cost=125_000.0,
            planning_age=95,
        ),
        citations=(
            FINKELSTEIN_POTERBA_2002,
            FINKELSTEIN_POTERBA_2004,
            GRUBER_MIT_14_41,
            SOA_2012_IAM,
            SSA_LIFE_TABLE_2023,
        ),
    ),
    SpiaPreset(
        id="high_longevity_female",
        name="High-Longevity Female Retiree",
        short_name="High Longevity",
        tagline="Nearly half of healthy 65-year-old women reach age 90, amplifying lifetime mortality credits.",
        summary=(
            "A healthy 65-year-old woman (0.70x SSA female mortality) has a remaining life expectancy "
            "over 23 years and a ~48% probability of reaching age 90 (~26% to age 95). Self-insuring "
            "$52,000/yr spending with a TIPS ladder to age 98 leaves substantial idle wealth on early "
            "death, whereas an inflation-indexed SPIA delivers a 5.23% real payout (vs. 4.13% TIPS "
            "ladder, +110 bps) at a 0.951 personal MWR—yielding a large welfare gain (+18.6% AEW) "
            "while reserving $140,000 for elevated female care risk (60%)."
        ),
        parameters=SpiaParams(
            purchase_age=65,
            sex="female",
            wealth=600_000.0,
            target_annual_spending=52_000.0,
            ss_annual_real=24_000.0,
            ss_start_age=65,
            real_rate=0.02,
            inflation_rate=0.0225,
            insurer_load=0.05,
            cola_mode="real_cpi",
            period_certain_years=0,
            health_multiplier=0.70,
            risk_aversion=3.5,
            bequest_strength=0.5,
            ltc_shock_prob=0.60,
            ltc_shock_cost=140_000.0,
            planning_age=98,
        ),
        citations=(
            DAVIDOFF_BROWN_DIAMOND_2005,
            MITCHELL_ET_AL_1999,
            SSA_LIFE_TABLE_2023,
            SOA_2012_IAM,
            HHS_ASPE_LTSS_2022,
        ),
    ),
    SpiaPreset(
        id="inflation_shock",
        name="Nominal SPIA Under 4.5% Inflation Regime",
        short_name="Inflation Risk",
        tagline="Fixed nominal checks lose 59% of real purchasing power by age 85 under persistent 4.5% CPI.",
        summary=(
            "Almost all U.S. retail immediate annuities pay fixed nominal dollars because private "
            "insurers rarely offer true CPI-indexed contracts. Under a 4.5% inflation regime with "
            "ongoing inflation uncertainty, a nominal SPIA pays an eye-catching 8.30% upfront yet "
            "loses over half its real buying power by age 85 and 73% by age 95—turning full "
            "annuitization into a severe welfare loss and making real-asset liquidity essential."
        ),
        parameters=SpiaParams(
            purchase_age=65,
            sex="unisex",
            wealth=500_000.0,
            target_annual_spending=50_000.0,
            ss_annual_real=28_000.0,
            ss_start_age=65,
            real_rate=0.02,
            inflation_rate=0.045,
            insurer_load=0.05,
            cola_mode="nominal",
            period_certain_years=0,
            health_multiplier=0.90,
            risk_aversion=3.5,
            bequest_strength=1.5,
            ltc_shock_prob=0.56,
            ltc_shock_cost=125_000.0,
            planning_age=95,
        ),
        citations=(BROWN_2007, DAVIDOFF_BROWN_DIAMOND_2005, POTERBA_SOLOMON_2025),
    ),
    SpiaPreset(
        id="bequest_and_liquidity",
        name="Bequest Motive & Uninsured Care-Shock Buffer",
        short_name="Bequest & LTC",
        tagline=(
            "Estate goals and a 65% chance of a $250k care bill keep half of savings liquid "
            "and favor a 60/40 portfolio."
        ),
        summary=(
            "Retirees who value leaving an estate to heirs and self-insuring a major late-life "
            "long-term-care shock ($250,000, matching ~2 years of CareScout 2025 nursing-home medians) "
            "face a sharp liquidity trade-off: an irreversible SPIA cannot be tapped for lump-sum "
            "care bills. Adding a 10-year period-certain guarantee shrinks adverse selection "
            "(Finkelstein & Poterba 2004), yet a liquid 60/40 portfolio still outperforms fixed "
            "annuitization while full annuitization destroys wealth-equivalent utility."
        ),
        parameters=SpiaParams(
            purchase_age=65,
            sex="unisex",
            wealth=800_000.0,
            target_annual_spending=65_000.0,
            ss_annual_real=34_000.0,
            ss_start_age=65,
            real_rate=0.02,
            inflation_rate=0.0225,
            insurer_load=0.05,
            cola_mode="nominal",
            period_certain_years=10,
            health_multiplier=0.95,
            risk_aversion=2.5,
            bequest_strength=3.5,
            ltc_shock_prob=0.65,
            ltc_shock_cost=250_000.0,
            planning_age=95,
        ),
        citations=(
            BROWN_2007,
            FINKELSTEIN_POTERBA_2004,
            HHS_ASPE_LTSS_2022,
            CARESCOUT_COST_OF_CARE_2025,
            POTERBA_SOLOMON_2025,
        ),
    ),
)

PRESETS_BY_ID: dict[str, SpiaPreset] = {preset.id: preset for preset in PRESETS}


def get_preset(preset_id: str) -> SpiaPreset:
    """Return a canonical Study 03 benchmark preset by ID."""
    if preset_id not in PRESETS_BY_ID:
        available = ", ".join(PRESETS_BY_ID.keys())
        raise KeyError(f"Unknown preset {preset_id!r}. Available: {available}")
    return PRESETS_BY_ID[preset_id]
