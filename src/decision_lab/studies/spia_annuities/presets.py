"""Seven canonical empirical benchmark presets for Study 03 (SPIAs, Equity Blend, & Asset Location)."""

from __future__ import annotations

from dataclasses import dataclass

from decision_lab.studies.spia_annuities.citations import (
    AGARWAL_ET_AL_2009,
    ALL_CITATIONS,
    BLANCHETT_FINKE_2024,
    BROWN_2007,
    CARESCOUT_COST_OF_CARE_2025,
    DAVIDOFF_BROWN_DIAMOND_2005,
    ECFR_RMD_ANNUITIES,
    FINKELSTEIN_POTERBA_2002,
    FINKELSTEIN_POTERBA_2004,
    GRUBER_MIT_14_41,
    HHS_ASPE_LTSS_2022,
    HORNEFF_MAURER_MITCHELL_DUS_2008,
    INKMANN_LOPES_MICHAELIDES_2011,
    IRC_SECTION_1014,
    IRS_PUB_590B,
    IRS_PUB_939,
    IRS_TOPIC_409,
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
            "A 34% Traditional IRA annuity pairs a $35k/yr after-tax lifetime floor with "
            "53% invested in stocks and bonds and a 13% care reserve."
        ),
        summary=(
            "Healthy 65-year-old (0.72x mortality) with $500k in a Traditional IRA (22% bracket), "
            "$52k/yr after-tax budget, and $28k/yr Social Security. A 5.42% real SPIA (+100 bps over "
            "a 30-yr TIPS ladder) reaches 0.931 after-tax MWR with $0 upfront tax, making a 34% "
            "annuity ($170k) optimal beside 53% in a 59/41 portfolio and 13% care cash."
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
            account_type="traditional_ira",
            marginal_tax_rate=0.22,
            embedded_gain_share=0.40,
        ),
        citations=(
            YAARI_1965,
            MITCHELL_ET_AL_1999,
            INKMANN_LOPES_MICHAELIDES_2011,
            POTERBA_SOLOMON_2025,
            SSA_LIFE_TABLE_2023,
            SOA_2012_IAM,
            HHS_ASPE_LTSS_2022,
            IRS_PUB_590B,
            ECFR_RMD_ANNUITIES,
        ),
    ),
    SpiaPreset(
        id="early_retiree_50",
        name="Early Retiree (Age 50, SS at 70)",
        short_name="Early retiree 50",
        tagline=(
            "Skip a life annuity at 50 (0%): tiny mortality credits plus 6% taxable gain "
            "realization leave liquid equities and a TIPS bridge far ahead."
        ),
        summary=(
            "Retiring at 50 with $2.2M in a taxable brokerage (40% gains), $88k/yr after-tax budget, "
            "and $32k/yr Social Security at 70 creates a 20-year gap. Period-certain SPIAs have zero "
            "mortality credits, temp-life credits (+20 bps) lose to load, and 6% upfront LTCG tax "
            "cuts after-tax MWR to 0.793—making 0% annuity optimal."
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
            account_type="taxable",
            marginal_tax_rate=0.22,
            embedded_gain_share=0.40,
        ),
        citations=(
            HORNEFF_MAURER_MITCHELL_DUS_2008,
            SSA_LIFE_TABLE_2023,
            SOA_2012_IAM,
            IRS_PUB_939,
            IRS_TOPIC_409,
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
            "Bridging ages 67–69 via a TIPS ladder (~2.91x PIA) permanently raises real Social "
            "Security by +24% ($37.2k/yr on a $30k PIA)—an 8.24% implied real bridge yield vs. "
            "6.39% from a private age-70 real SPIA. That public floor cuts private annuity demand "
            "under 5% beside a 59/41 stock-bond portfolio."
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
            account_type="traditional_ira",
            marginal_tax_rate=0.22,
            embedded_gain_share=0.40,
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
        tagline="SOA annuitant pricing plus 5% load cuts MWR to 0.83, making 0% annuity optimal.",
        summary=(
            "Voluntary annuity buyers live ~3.3 years longer than the average 65-year-old U.S. man "
            "(SOA e_65 = 21.45 vs. SSA 18.11). That -10.8 pt adverse-selection wedge plus a 5% load "
            "drops nominal MWR to 0.830—making 0% annuity optimal while a liquid portfolio wins."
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
            account_type="traditional_ira",
            marginal_tax_rate=0.22,
            embedded_gain_share=0.40,
        ),
        citations=(
            FINKELSTEIN_POTERBA_2002,
            FINKELSTEIN_POTERBA_2004,
            INKMANN_LOPES_MICHAELIDES_2011,
            GRUBER_MIT_14_41,
            SOA_2012_IAM,
            SSA_LIFE_TABLE_2023,
        ),
    ),
    SpiaPreset(
        id="high_longevity_female",
        name="High-Longevity Female Retiree",
        short_name="High Longevity",
        tagline=(
            "Nearly half of healthy 65-year-old women reach age 90, making a 51% partial "
            "annuity worth +3.5% over staying invested while keeping 49% liquid."
        ),
        summary=(
            "Healthy 65-year-old woman (0.70x female mortality, ~48% chance to reach 90) with $600k "
            "in a Traditional IRA. A 5.23% real SPIA (+110 bps vs. TIPS ladder) achieves 0.951 "
            "after-tax MWR—making a 51% slice ($306k) worth +3.5% beside 29% invested and 20% care cash."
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
            account_type="traditional_ira",
            marginal_tax_rate=0.22,
            embedded_gain_share=0.40,
        ),
        citations=(
            DAVIDOFF_BROWN_DIAMOND_2005,
            MITCHELL_ET_AL_1999,
            INKMANN_LOPES_MICHAELIDES_2011,
            SSA_LIFE_TABLE_2023,
            SOA_2012_IAM,
            HHS_ASPE_LTSS_2022,
        ),
    ),
    SpiaPreset(
        id="inflation_shock",
        name="Nominal SPIA Under 4.5% Inflation Regime",
        short_name="Inflation Risk",
        tagline="Fixed nominal checks lose 59% of real buying power by age 85, cutting optimal share to ~3%.",
        summary=(
            "Most U.S. retail SPIAs pay fixed nominal dollars. Under 4.5% inflation with ongoing "
            "uncertainty, an 8.30% upfront payout loses over half its buying power by age 85 and "
            "73% by 95—cutting optimal share to ~3% (+0.02% edge) while real assets dominate."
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
            account_type="traditional_ira",
            marginal_tax_rate=0.22,
            embedded_gain_share=0.40,
        ),
        citations=(BROWN_2007, DAVIDOFF_BROWN_DIAMOND_2005, POTERBA_SOLOMON_2025),
    ),
    SpiaPreset(
        id="bequest_and_liquidity",
        name="Bequest Motive & Uninsured Care-Shock Buffer",
        short_name="Bequest & LTC",
        tagline=(
            "Estate goals, a 65% risk of a $250k care bill, and taxable step-up in basis make 0% annuity optimal."
        ),
        summary=(
            "With $800k in an appreciated taxable brokerage (40% gains), strong estate goals, and "
            "a 65% risk of a $250k care shock, buying a SPIA triggers 6% upfront LTCG tax (0.765 "
            "after-tax MWR) and forfeits §1014 basis step-up—making 0% annuity optimal."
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
            account_type="taxable",
            marginal_tax_rate=0.22,
            embedded_gain_share=0.40,
        ),
        citations=(
            BROWN_2007,
            FINKELSTEIN_POTERBA_2004,
            HHS_ASPE_LTSS_2022,
            CARESCOUT_COST_OF_CARE_2025,
            POTERBA_SOLOMON_2025,
            IRC_SECTION_1014,
            IRS_TOPIC_409,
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
