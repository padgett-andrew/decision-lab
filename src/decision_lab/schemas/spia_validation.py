"""Pydantic v2 contract schema for Study 03 Monte Carlo & calibration validation section."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from decision_lab.schemas.base import StrictSchemaModel

StrategyId = Literal[
    "equities_100",
    "self_insure_60_40",
    "pre_ss_bridge",
    "tips_ladder",
    "optimal_partial_spia",
    "full_spia",
]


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
