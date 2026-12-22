"""Pydantic v2 contract schema for Study 03 asset-location & federal tax comparison."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from decision_lab.schemas.base import StrictSchemaModel

AccountTypeId = Literal["traditional_ira", "taxable", "roth_ira"]


class AssetLocationAccountRow(StrictSchemaModel):
    """After-tax SPIA & retirement allocation comparison row for one account bucket."""

    account_type: AccountTypeId
    label: str
    priority_rank: int = Field(ge=1, le=3)
    priority_verdict: str
    upfront_tax_rate: float = Field(ge=0.0, le=0.50)
    upfront_tax_per_100k: float = Field(ge=0.0)
    upfront_tax_cost_dollars: float = Field(ge=0.0)
    exclusion_ratio: float = Field(ge=0.0, le=1.0)
    basis_recovery_years: int = Field(ge=0, le=60)
    after_tax_mwr_buyer: float = Field(gt=0.0)
    optimal_annuity_share: float = Field(ge=0.0, le=1.0)
    optimal_reserve_share: float = Field(ge=0.0, le=1.0)
    optimal_drawdown_share: float = Field(ge=0.0, le=1.0)
    aew_optimal: float = Field(ge=1.0)
    aew_full_spia: float = Field(gt=0.0)
    initial_after_tax_guaranteed_income: float = Field(ge=0.0)
    expected_after_tax_bequest: float = Field(ge=0.0)
    tax_treatment_summary: str
    asset_location_note: str


class AssetLocationComparisonSection(StrictSchemaModel):
    """Exact 3-account comparison (Traditional IRA, Taxable brokerage, Roth IRA) for baseline retiree."""

    preset_id: str
    marginal_tax_rate: float = Field(ge=0.10, le=0.37)
    ltcg_rate: float = Field(ge=0.0, le=0.25)
    embedded_gain_share: float = Field(ge=0.0, le=0.80)
    qlac_limit_2026: float = Field(gt=0.0)
    qlac_limit_2027: float = Field(gt=0.0)
    rmd_start_age: int = Field(ge=70, le=75)
    accounts: list[AssetLocationAccountRow] = Field(min_length=3, max_length=3)
    citation_ids: list[str] = Field(min_length=3)

    @model_validator(mode="after")
    def _validate_three_distinct_accounts(self) -> AssetLocationComparisonSection:
        seen = {row.account_type for row in self.accounts}
        expected = {"traditional_ira", "taxable", "roth_ira"}
        if seen != expected:
            raise ValueError(f"asset_location_comparison must include {sorted(expected)}, got {sorted(seen)}")
        return self
