"""Six canonical empirical benchmark presets for Study 03 (SPIAs & The Annuity Puzzle)."""

from __future__ import annotations

from dataclasses import dataclass

from decision_lab.studies.spia_annuities.citations import (
    ALL_CITATIONS,
    BROWN_2007,
    DAVIDOFF_BROWN_DIAMOND_2005,
    FINKELSTEIN_POTERBA_2002,
    FINKELSTEIN_POTERBA_2004,
    GRUBER_MIT_14_41,
    METHODOLOGY_CITATIONS,
    MITCHELL_ET_AL_1999,
    POTERBA_SOLOMON_2025,
    SOA_2012_IAM,
    SSA_DRC_RULES,
    SSA_LIFE_TABLE_2023,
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
            "Above-average longevity neutralizes adverse selection, making partial "
            "annuitization worth +12.9% wealth."
        ),
        summary=(
            "A healthy 65-year-old retiree (0.72x general-population mortality, matching voluntary "
            "annuitant longevity) with $500,000 in savings and a $28,000/yr real Social Security floor "
            "faces an inflation-indexed SPIA paying 5.42% real vs. 4.42% from a 30-year TIPS ladder "
            "(+100 bps mortality credit). Private health selection lifts personal Money's Worth Ratio "
            "from 0.840 to 0.931, making an 86% partial annuity optimal while keeping a ~14% liquid "
            "buffer for late-life care shocks."
        ),
        parameters=SpiaParams(
            purchase_age=65,
            sex="unisex",
            wealth=500_000.0,
            ss_annual_real=28_000.0,
            real_rate=0.02,
            inflation_rate=0.0225,
            insurer_load=0.05,
            cola_mode="real_cpi",
            period_certain_years=0,
            health_multiplier=0.72,
            risk_aversion=3.0,
            bequest_strength=0.6,
            liquidity_shock_share=0.15,
            planning_age=95,
        ),
        citations=(YAARI_1965, MITCHELL_ET_AL_1999, POTERBA_SOLOMON_2025, SSA_LIFE_TABLE_2023, SOA_2012_IAM),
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
            "age-67 bridge capital (7.77% immediate at 70) vs. 6.39% from a private age-70 real SPIA. "
            "Because mandatory universal pooling eliminates adverse selection and insurer load, a "
            "larger Social Security floor crowds out part of the need for private annuitization."
        ),
        parameters=SpiaParams(
            purchase_age=67,
            sex="unisex",
            wealth=500_000.0,
            ss_annual_real=37_200.0,
            real_rate=0.02,
            inflation_rate=0.0225,
            insurer_load=0.05,
            cola_mode="real_cpi",
            period_certain_years=0,
            health_multiplier=0.80,
            risk_aversion=3.0,
            bequest_strength=0.8,
            liquidity_shock_share=0.15,
            planning_age=95,
        ),
        citations=(SSA_DRC_RULES, GRUBER_MIT_14_41, MITCHELL_ET_AL_1999, SSA_LIFE_TABLE_2023),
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
            "0.830—shrinking optimal annuitization to a modest partial slice while making 100% "
            "annuitization strongly value-destructive."
        ),
        parameters=SpiaParams(
            purchase_age=65,
            sex="male",
            wealth=500_000.0,
            ss_annual_real=28_000.0,
            real_rate=0.02,
            inflation_rate=0.0225,
            insurer_load=0.05,
            cola_mode="nominal",
            period_certain_years=0,
            health_multiplier=1.05,
            risk_aversion=3.0,
            bequest_strength=1.5,
            liquidity_shock_share=0.20,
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
            "with a TIPS ladder to age 98 leaves substantial idle wealth if she dies earlier, whereas "
            "an inflation-indexed SPIA delivers a 5.23% real payout (vs. 4.13% TIPS ladder, +110 bps) "
            "at a 0.951 personal MWR—yielding a large welfare gain (+17.1% Annuity Equivalent Wealth)."
        ),
        parameters=SpiaParams(
            purchase_age=65,
            sex="female",
            wealth=600_000.0,
            ss_annual_real=24_000.0,
            real_rate=0.02,
            inflation_rate=0.0225,
            insurer_load=0.05,
            cola_mode="real_cpi",
            period_certain_years=0,
            health_multiplier=0.70,
            risk_aversion=3.5,
            bequest_strength=0.5,
            liquidity_shock_share=0.12,
            planning_age=98,
        ),
        citations=(DAVIDOFF_BROWN_DIAMOND_2005, MITCHELL_ET_AL_1999, SSA_LIFE_TABLE_2023, SOA_2012_IAM),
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
            "annuitization into a severe welfare loss and making an inflation-protected TIPS reserve "
            "essential."
        ),
        parameters=SpiaParams(
            purchase_age=65,
            sex="unisex",
            wealth=500_000.0,
            ss_annual_real=28_000.0,
            real_rate=0.02,
            inflation_rate=0.045,
            insurer_load=0.05,
            cola_mode="nominal",
            period_certain_years=0,
            health_multiplier=0.90,
            risk_aversion=3.5,
            bequest_strength=1.5,
            liquidity_shock_share=0.20,
            planning_age=95,
        ),
        citations=(BROWN_2007, DAVIDOFF_BROWN_DIAMOND_2005, POTERBA_SOLOMON_2025),
    ),
    SpiaPreset(
        id="bequest_and_liquidity",
        name="Bequest Motive & Uninsured Care-Shock Buffer",
        short_name="Bequest & LTC",
        tagline=(
            "Estate goals and a 30% late-life care reserve cap optimal annuitization well below half of wealth."
        ),
        summary=(
            "Retirees who value leaving an estate to heirs and self-insuring a major late-life "
            "long-term-care shock (30% of savings) face a sharp liquidity trade-off: an irreversible "
            "SPIA cannot be tapped for lump-sum care bills. Adding a 10-year period-certain guarantee "
            "shrinks the adverse-selection wedge (Finkelstein & Poterba 2004), yet optimal allocation "
            "still keeps over half of savings liquid while full annuitization destroys half of "
            "wealth-equivalent utility."
        ),
        parameters=SpiaParams(
            purchase_age=65,
            sex="unisex",
            wealth=800_000.0,
            ss_annual_real=34_000.0,
            real_rate=0.02,
            inflation_rate=0.0225,
            insurer_load=0.05,
            cola_mode="nominal",
            period_certain_years=10,
            health_multiplier=0.95,
            risk_aversion=2.5,
            bequest_strength=3.5,
            liquidity_shock_share=0.30,
            planning_age=95,
        ),
        citations=(BROWN_2007, FINKELSTEIN_POTERBA_2004, DAVIDOFF_BROWN_DIAMOND_2005, POTERBA_SOLOMON_2025),
    ),
)

PRESETS_BY_ID: dict[str, SpiaPreset] = {preset.id: preset for preset in PRESETS}


def get_preset(preset_id: str) -> SpiaPreset:
    """Return a canonical Study 03 benchmark preset by ID."""
    if preset_id not in PRESETS_BY_ID:
        available = ", ".join(PRESETS_BY_ID.keys())
        raise KeyError(f"Unknown preset {preset_id!r}. Available: {available}")
    return PRESETS_BY_ID[preset_id]
