"""Pydantic v2 contract schema for Study 03 (SPIAs & The Annuity Puzzle) web JSON bundle."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from decision_lab.schemas.base import StrictSchemaModel
from decision_lab.schemas.spia_product_landscape import ProductLandscapeSection

SPIA_SCHEMA_VERSION: Literal["1.0.0"] = "1.0.0"
SPIA_SCHEMA_ID = "https://apadgett.com/schemas/decision-lab/spia-annuities.v1.schema.json"
SPIA_SCHEMA_FILENAME = "spia-annuities.v1.schema.json"

SexId = Literal["male", "female", "unisex"]
ColaModeId = Literal["real_cpi", "nominal", "fixed_3pct"]
StrategyId = Literal[
    "equities_100",
    "self_insure_60_40",
    "pre_ss_bridge",
    "tips_ladder",
    "optimal_partial_spia",
    "full_spia",
]


class SpiaCitationEntry(StrictSchemaModel):
    id: str
    short: str
    full: str
    url: str | None = None


class SpiaMethodology(StrictSchemaModel):
    mortality_model: str
    pricing_model: str
    mwr_decomposition: str
    social_security_model: str
    utility_model: str
    validation_model: str


class MortalityTableAnchorsSchema(StrictSchemaModel):
    source_label: str
    terminal_age: int = Field(ge=100, le=120)
    anchor_ages: list[int] = Field(min_length=5)
    male_qx: list[float] = Field(min_length=5)
    female_qx: list[float] = Field(min_length=5)
    annuitant_male_qx: list[float] = Field(min_length=5)
    annuitant_female_qx: list[float] = Field(min_length=5)

    @model_validator(mode="after")
    def _validate_anchor_lengths(self) -> MortalityTableAnchorsSchema:
        lengths = {
            len(self.anchor_ages),
            len(self.male_qx),
            len(self.female_qx),
            len(self.annuitant_male_qx),
            len(self.annuitant_female_qx),
        }
        if len(lengths) != 1:
            raise ValueError(f"MortalityTableAnchorsSchema column lengths mismatch: {sorted(lengths)}")
        if self.anchor_ages != sorted(set(self.anchor_ages)):
            raise ValueError("anchor_ages must be strictly increasing")
        if self.anchor_ages[-1] != self.terminal_age:
            raise ValueError("anchor_ages must end at terminal_age")
        return self


class SpiaBundleMeta(StrictSchemaModel):
    study_slug: Literal["spia_annuities"]
    title: str
    subtitle: str
    domain: str
    schema_version: Literal["1.0.0"]
    generated_utc: str
    methodology: SpiaMethodology
    mortality_table_anchors: MortalityTableAnchorsSchema
    methodology_citation_ids: list[str]
    citations: list[SpiaCitationEntry]


class SpiaPresetParameters(StrictSchemaModel):
    purchase_age: int = Field(ge=40, le=80)
    sex: SexId
    wealth: float = Field(ge=100_000.0, le=10_000_000.0)
    target_annual_spending: float = Field(ge=25_000.0, le=300_000.0)
    ss_annual_real: float = Field(ge=0.0, le=100_000.0)
    ss_start_age: int = Field(ge=62, le=70)
    real_rate: float = Field(ge=-0.01, le=0.08)
    inflation_rate: float = Field(ge=0.0, le=0.10)
    insurer_load: float = Field(ge=0.0, le=0.20)
    cola_mode: ColaModeId
    period_certain_years: int = Field(ge=0, le=20)
    health_multiplier: float = Field(ge=0.25, le=3.50)
    risk_aversion: float = Field(ge=0.0, le=8.0)
    bequest_strength: float = Field(ge=0.0, le=6.0)
    ltc_shock_prob: float = Field(ge=0.0, le=0.80)
    ltc_shock_cost: float = Field(ge=0.0, le=500_000.0)
    planning_age: int = Field(ge=80, le=110)

    @model_validator(mode="after")
    def _validate_planning_horizon(self) -> SpiaPresetParameters:
        if self.planning_age <= self.purchase_age:
            raise ValueError(f"planning_age ({self.planning_age}) must exceed purchase_age ({self.purchase_age})")
        return self


class SpiaPricingSummary(StrictSchemaModel):
    fair_payout_rate_general_pop: float = Field(gt=0.0)
    fair_payout_rate_annuitant: float = Field(gt=0.0)
    market_payout_rate: float = Field(gt=0.0)
    annual_initial_income_per_100k: float = Field(gt=0.0)
    tips_ladder_payout_rate: float = Field(gt=0.0)
    mortality_credit_rate_boost: float
    mortality_credit_annual_dollars: float
    mwr_actuarially_fair: float = Field(gt=0.0)
    mwr_annuitant: float = Field(gt=0.0)
    mwr_general_pop: float = Field(gt=0.0)
    mwr_buyer: float = Field(gt=0.0)
    load_wedge: float
    adverse_selection_wedge: float
    health_selection_edge: float
    breakeven_real_age: float = Field(gt=40.0)
    breakeven_pv_age: float = Field(gt=40.0)
    prob_beat_breakeven_pv: float = Field(ge=0.0, le=1.0)
    life_expectancy_buyer: float = Field(gt=0.0)
    life_expectancy_general_pop: float = Field(gt=0.0)
    life_expectancy_annuitant: float = Field(gt=0.0)
    prob_survive_85: float = Field(ge=0.0, le=1.0)
    prob_survive_90: float = Field(ge=0.0, le=1.0)
    prob_survive_95: float = Field(ge=0.0, le=1.0)


class OptimalAnnuitizationSummary(StrictSchemaModel):
    optimal_annuity_share: float = Field(ge=0.0, le=1.0)
    optimal_reserve_share: float = Field(ge=0.0, le=1.0)
    optimal_drawdown_share: float = Field(ge=0.0, le=1.0)
    aew_optimal: float = Field(ge=1.0)
    aew_full_spia: float = Field(gt=0.0)
    welfare_gain_dollars: float = Field(ge=0.0)
    guaranteed_floor_share_at_85: float = Field(ge=0.0, le=1.0)


class StrategyComparisonRow(StrictSchemaModel):
    strategy_id: StrategyId
    label: str
    annuity_share: float = Field(ge=0.0, le=1.0)
    initial_annual_real_income: float = Field(ge=0.0)
    income_at_85_real: float = Field(ge=0.0)
    income_at_95_real: float = Field(ge=0.0)
    expected_real_bequest: float = Field(ge=0.0)
    liquidity_at_age_80: float = Field(ge=0.0)
    aew: float = Field(gt=0.0)
    shortfall_age: int | None = Field(default=None, ge=40, le=115)


class AgeTrajectoryColumns(StrictSchemaModel):
    ages: list[int] = Field(min_length=5)
    survival_buyer: list[float] = Field(min_length=5)
    survival_general_pop: list[float] = Field(min_length=5)
    income_tips_ladder: list[float] = Field(min_length=5)
    income_pre_ss_bridge: list[float] | None = None
    income_optimal_spia: list[float] = Field(min_length=5)
    income_full_spia: list[float] = Field(min_length=5)
    income_ss_floor: list[float] = Field(min_length=5)

    @model_validator(mode="after")
    def _validate_equal_lengths(self) -> AgeTrajectoryColumns:
        lengths = {
            len(self.ages),
            len(self.survival_buyer),
            len(self.survival_general_pop),
            len(self.income_tips_ladder),
            len(self.income_optimal_spia),
            len(self.income_full_spia),
            len(self.income_ss_floor),
        }
        if self.income_pre_ss_bridge is not None:
            lengths.add(len(self.income_pre_ss_bridge))
        if len(lengths) != 1:
            raise ValueError(f"AgeTrajectoryColumns column lengths mismatch: {sorted(lengths)}")
        return self


class SpiaPresetEntry(StrictSchemaModel):
    id: str
    name: str
    short_name: str
    tagline: str
    summary: str
    parameters: SpiaPresetParameters
    citation_ids: list[str]
    pricing: SpiaPricingSummary
    optimal: OptimalAnnuitizationSummary
    strategies: list[StrategyComparisonRow] = Field(min_length=5, max_length=5)
    trajectory: AgeTrajectoryColumns


class PuzzleWaterfallStep(StrictSchemaModel):
    step_id: str
    label: str
    friction_added: str
    optimal_annuity_share: float = Field(ge=0.0, le=1.0)
    delta_share: float
    aew: float = Field(ge=1.0)
    mwr_buyer: float = Field(gt=0.0)
    is_empirical_benchmark: bool


class SocialSecurityClaimOption(StrictSchemaModel):
    claim_age: int = Field(ge=62, le=70)
    benefit_factor: float = Field(gt=0.0)
    annual_real_benefit: float = Field(gt=0.0)
    pv_at_62_general_pop: float = Field(gt=0.0)
    pv_at_62_healthy: float = Field(gt=0.0)
    pv_at_62_female: float = Field(gt=0.0)
    cumulative_real_at_85: float = Field(gt=0.0)
    cumulative_real_at_90: float = Field(gt=0.0)


class SocialSecurityBridgeComparison(StrictSchemaModel):
    bridge_tips_cost_at_67: float = Field(gt=0.0)
    extra_annual_real_benefit: float = Field(gt=0.0)
    implied_real_payout_rate_on_bridge_67: float = Field(gt=0.0)
    implied_immediate_real_payout_rate_at_70: float = Field(gt=0.0)
    private_real_spia_payout_rate_at_70: float = Field(gt=0.0)
    private_nominal_spia_payout_rate_at_70: float = Field(gt=0.0)
    mwr_delay_general_pop: float = Field(gt=0.0)
    mwr_delay_healthy: float = Field(gt=0.0)
    mwr_delay_female: float = Field(gt=0.0)
    mwr_private_real_spia_general_pop: float = Field(gt=0.0)
    mwr_private_real_spia_healthy: float = Field(gt=0.0)
    breakeven_age_real: float = Field(gt=70.0)
    breakeven_age_pv: float = Field(gt=70.0)


class SocialSecurityBridgeSection(StrictSchemaModel):
    pia_annual_real: float = Field(gt=0.0)
    real_rate: float = Field(ge=-0.01, le=0.08)
    insurer_load: float = Field(ge=0.0, le=0.20)
    claiming_options: list[SocialSecurityClaimOption] = Field(min_length=3, max_length=3)
    bridge_67_to_70: SocialSecurityBridgeComparison


class EarlyRetirementBridgeSummary(StrictSchemaModel):
    preset_id: str
    purchase_age: int = Field(ge=40, le=69)
    ss_start_age: int = Field(ge=62, le=70)
    bridge_years: int = Field(ge=1, le=30)
    bridge_annual_real: float = Field(gt=0.0)
    tips_bridge_cost: float = Field(gt=0.0)
    tips_bridge_payout_rate: float = Field(gt=0.0)
    period_certain_spia_cost: float = Field(gt=0.0)
    period_certain_payout_rate: float = Field(gt=0.0)
    period_certain_cost_diff: float
    period_certain_mortality_credit_bps: float = Field(ge=0.0, le=0.0)
    temp_life_gross_payout_rate: float = Field(gt=0.0)
    temp_life_net_payout_rate: float = Field(gt=0.0)
    temp_life_mortality_credit_bps: float = Field(ge=0.0)
    temp_life_cum_mortality_prob: float = Field(ge=0.0, le=1.0)
    remaining_investable_wealth: float = Field(ge=0.0)
    bridge_share_of_wealth: float = Field(ge=0.0, le=1.0)


class HealthSweepSeries(StrictSchemaModel):
    mwr_buyer: list[float] = Field(min_length=5)
    optimal_annuity_share: list[float] = Field(min_length=5)
    aew_optimal: list[float] = Field(min_length=5)
    life_expectancy: list[float] = Field(min_length=5)
    breakeven_pv_age: list[float] = Field(min_length=5)

    @model_validator(mode="after")
    def _validate_equal_lengths(self) -> HealthSweepSeries:
        lengths = {
            len(self.mwr_buyer),
            len(self.optimal_annuity_share),
            len(self.aew_optimal),
            len(self.life_expectancy),
            len(self.breakeven_pv_age),
        }
        if len(lengths) != 1:
            raise ValueError(f"HealthSweepSeries column lengths mismatch: {sorted(lengths)}")
        return self


class HealthSweepSection(StrictSchemaModel):
    health_multiplier_grid: list[float] = Field(min_length=5)
    by_preset: dict[str, HealthSweepSeries]

    @model_validator(mode="after")
    def _validate_grid_alignment(self) -> HealthSweepSection:
        expected = len(self.health_multiplier_grid)
        for pid, series in self.by_preset.items():
            if len(series.mwr_buyer) != expected:
                raise ValueError(
                    f"Health sweep for {pid!r} has length {len(series.mwr_buyer)}, expected {expected}"
                )
        return self


class SpiaDecisionSummaryEntry(StrictSchemaModel):
    mean: float
    median: float
    ci_low: float
    ci_high: float
    prob_positive: float = Field(ge=0.0, le=1.0)
    n_draws: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_ci_order(self) -> SpiaDecisionSummaryEntry:
        if not (self.ci_low <= self.median <= self.ci_high):
            raise ValueError(
                f"Expected ci_low <= median <= ci_high, got ({self.ci_low}, {self.median}, {self.ci_high})"
            )
        return self


class ValidationConfigSummary(StrictSchemaModel):
    n_draws: int = Field(ge=100)
    seed: int
    equity_real_mean: float
    equity_real_sd: float = Field(gt=0.0)
    bond_real_mean: float
    bond_real_sd: float = Field(gt=0.0)
    inflation_mean: float
    inflation_sd: float = Field(gt=0.0)
    inflation_ar1: float = Field(ge=0.0, lt=1.0)
    equity_bond_corr: float = Field(ge=-1.0, le=1.0)
    cohort_size_scoring: int = Field(ge=500)


class MonteCarloStrategyRow(StrictSchemaModel):
    strategy_id: StrategyId
    label: str
    shortfall_prob: float = Field(ge=0.0, le=1.0)
    real_income_at_90: SpiaDecisionSummaryEntry
    realized_utility_gain_vs_tips_pct: SpiaDecisionSummaryEntry | None = None
    realized_utility_gain_vs_60_40_pct: SpiaDecisionSummaryEntry | None = None


class CalibrationScoreRow(StrictSchemaModel):
    model: str
    label: str
    brier_score: float = Field(ge=0.0, le=1.0)
    log_loss: float = Field(ge=0.0)
    mean_predicted: float = Field(ge=0.0, le=1.0)
    observed_rate: float = Field(ge=0.0, le=1.0)


class SpiaValidationSection(StrictSchemaModel):
    simulation_config: ValidationConfigSummary
    strategy_outcomes: list[MonteCarloStrategyRow] = Field(min_length=5, max_length=5)
    survival_calibration: list[CalibrationScoreRow] = Field(min_length=3)
    shortfall_calibration: list[CalibrationScoreRow] = Field(min_length=3)


class SpiaWebBundle(StrictSchemaModel):
    """Versioned contract for `apadgett-com/src/data/decision-lab-spia.json`."""

    meta: SpiaBundleMeta
    presets: list[SpiaPresetEntry] = Field(min_length=1)
    puzzle_waterfall: list[PuzzleWaterfallStep] = Field(min_length=4)
    social_security_bridge: SocialSecurityBridgeSection
    early_retirement_bridge: EarlyRetirementBridgeSummary
    health_sweep: HealthSweepSection
    validation: SpiaValidationSection
    product_landscape: ProductLandscapeSection

    def _check_citations(self, label: str, ids: list[str], known: set[str]) -> None:
        missing = [cid for cid in ids if cid not in known]
        if missing:
            raise ValueError(f"Unknown citation IDs in {label}: {missing}")

    @model_validator(mode="after")
    def _validate_referential_integrity(self) -> SpiaWebBundle:
        citation_ids = {c.id for c in self.meta.citations}
        self._check_citations("methodology", self.meta.methodology_citation_ids, citation_ids)
        self._check_citations("product_landscape", self.product_landscape.citation_ids, citation_ids)
        self._check_citations(
            "product_landscape.market_sales_mix",
            [self.product_landscape.market_sales_mix.citation_id],
            citation_ids,
        )
        for product in self.product_landscape.products:
            self._check_citations(f"product {product.id!r}", product.citation_ids, citation_ids)
        for preset in self.presets:
            self._check_citations(f"preset {preset.id!r}", preset.citation_ids, citation_ids)
            if preset.id not in self.health_sweep.by_preset:
                raise ValueError(f"Preset {preset.id!r} missing from health_sweep.by_preset")
        return self
