"""Pydantic v2 strict contract models for Study 03's Insurance & Annuity Product Landscape section."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from decision_lab.schemas.base import StrictSchemaModel

ProductCategoryId = Literal[
    "pure_longevity_pool",
    "pure_mortality_pool",
    "bundled_life_wrapper",
    "indexed_annuity_wrapper",
    "market_annuity_wrapper",
]
ProductId = Literal["spia", "term_life", "whole_life", "fia", "rila", "variable_annuity"]
PayoffStrategyId = Literal["index_fund", "rila_10_buffer", "fia_0_floor", "fixed_treasury"]

EXPECTED_PAYOFF_STRATEGIES: frozenset[str] = frozenset(
    {"index_fund", "rila_10_buffer", "fia_0_floor", "fixed_treasury"}
)
EXPECTED_PRODUCT_IDS: frozenset[str] = frozenset(
    {"spia", "term_life", "whole_life", "fia", "rila", "variable_annuity"}
)


class PayoffModelAssumptions(StrictSchemaModel):
    dividend_yield_modern: float = Field(ge=0.0, le=0.10)
    dividend_yield_historical_avg: float = Field(ge=0.0, le=0.10)
    index_expense_ratio: float = Field(ge=0.0, le=0.02)
    rila_buffer: float = Field(gt=0.0, le=0.50)
    rila_cap: float = Field(gt=0.0, le=0.50)
    fia_floor: float = Field(ge=-0.10, le=0.05)
    fia_cap: float = Field(gt=0.0, le=0.30)
    nominal_bond_yield: float = Field(ge=0.0, le=0.15)
    note: str


class PayoffCurveColumns(StrictSchemaModel):
    sp500_total_return: list[float] = Field(min_length=41, max_length=41)
    index_fund: list[float] = Field(min_length=41, max_length=41)
    rila_10_buffer: list[float] = Field(min_length=41, max_length=41)
    fia_0_floor: list[float] = Field(min_length=41, max_length=41)
    fixed_treasury: list[float] = Field(min_length=41, max_length=41)

    @model_validator(mode="after")
    def _validate_payoff_grid(self) -> PayoffCurveColumns:
        lengths = {
            len(self.sp500_total_return),
            len(self.index_fund),
            len(self.rila_10_buffer),
            len(self.fia_0_floor),
            len(self.fixed_treasury),
        }
        if len(lengths) != 1:
            raise ValueError(f"PayoffCurveColumns column lengths mismatch: {sorted(lengths)}")
        if self.sp500_total_return != sorted(set(self.sp500_total_return)):
            raise ValueError("sp500_total_return grid must be strictly increasing")
        return self


class HistoricalBacktestRow(StrictSchemaModel):
    strategy_id: PayoffStrategyId
    label: str
    cagr: float = Field(ge=-0.50, le=0.50)
    avg_annual_return: float = Field(ge=-0.50, le=0.50)
    worst_1yr_return: float = Field(ge=-0.95, le=0.50)
    best_1yr_return: float = Field(ge=-0.50, le=1.50)
    pct_negative_years: float = Field(ge=0.0, le=1.0)
    median_10yr_ending_value: float = Field(gt=0.0)
    worst_10yr_ending_value: float = Field(gt=0.0)


class HistoricalBacktestSection(StrictSchemaModel):
    start_year: int = Field(ge=1900, le=2025)
    end_year: int = Field(ge=2020, le=2030)
    n_years: int = Field(ge=50)
    n_rolling_10yr_windows: int = Field(ge=40)
    initial_investment: float = Field(gt=0.0)
    dividend_yield_assumed: float = Field(ge=0.0, le=0.10)
    rila_cagr_at_long_run_dividend_yield: float = Field(ge=-0.50, le=0.50)
    fia_cagr_at_long_run_dividend_yield: float = Field(ge=-0.50, le=0.50)
    source_label: str
    methodology_note: str
    strategies: list[HistoricalBacktestRow] = Field(min_length=4, max_length=4)

    @model_validator(mode="after")
    def _validate_backtest(self) -> HistoricalBacktestSection:
        expected_years = self.end_year - self.start_year + 1
        if self.n_years != expected_years:
            raise ValueError(f"n_years ({self.n_years}) does not match span {self.start_year}-{self.end_year}")
        if self.n_rolling_10yr_windows != self.n_years - 9:
            raise ValueError(f"n_rolling_10yr_windows ({self.n_rolling_10yr_windows}) must equal n_years - 9")
        found = {row.strategy_id for row in self.strategies}
        if found != EXPECTED_PAYOFF_STRATEGIES:
            raise ValueError(
                f"Expected backtest strategies {sorted(EXPECTED_PAYOFF_STRATEGIES)}, got {sorted(found)}"
            )
        return self


class MarketSalesSegment(StrictSchemaModel):
    id: str
    label: str
    sales_billions: float = Field(gt=0.0)
    share_pct: float = Field(gt=0.0, le=100.0)
    is_pure_longevity_pool: bool


SALES_TOTAL_TOLERANCE_BILLIONS = 0.5
SHARE_PCT_TARGET = 100.0
SHARE_PCT_TOLERANCE = 0.5


class MarketSalesMixSection(StrictSchemaModel):
    year: int = Field(ge=2020, le=2030)
    source_label: str
    citation_id: str
    total_sales_billions: float = Field(gt=0.0)
    spia_share_pct: float = Field(ge=0.0, le=100.0)
    income_annuity_share_pct: float = Field(ge=0.0, le=100.0)
    indexed_share_pct: float = Field(ge=0.0, le=100.0)
    indexed_and_variable_share_pct: float = Field(ge=0.0, le=100.0)
    segments: list[MarketSalesSegment] = Field(min_length=4)

    @model_validator(mode="after")
    def _validate_market_totals(self) -> MarketSalesMixSection:
        seg_total = sum(seg.sales_billions for seg in self.segments)
        if abs(seg_total - self.total_sales_billions) > SALES_TOTAL_TOLERANCE_BILLIONS:
            raise ValueError(
                f"Segment sales ({seg_total:.2f}B) differ from total_sales_billions ({self.total_sales_billions})"
            )
        share_total = sum(seg.share_pct for seg in self.segments)
        if abs(share_total - SHARE_PCT_TARGET) > SHARE_PCT_TOLERANCE:
            raise ValueError(f"Segment share_pct total ({share_total:.2f}%) must sum to ~100%")
        return self


class ProductComparisonEntry(StrictSchemaModel):
    id: ProductId
    name: str
    short_name: str
    category: ProductCategoryId
    risk_pooled: str
    pooling_mechanism: str
    liquidity_lock: str
    typical_cost_or_drag: str
    best_fit: str
    main_tradeoff: str
    citation_ids: list[str] = Field(min_length=1)


class ProductLandscapeSection(StrictSchemaModel):
    payoff_assumptions: PayoffModelAssumptions
    payoff_curve: PayoffCurveColumns
    historical_backtest: HistoricalBacktestSection
    market_sales_mix: MarketSalesMixSection
    products: list[ProductComparisonEntry] = Field(min_length=6, max_length=6)
    citation_ids: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_product_ids(self) -> ProductLandscapeSection:
        found = {p.id for p in self.products}
        if found != EXPECTED_PRODUCT_IDS:
            raise ValueError(f"Expected product IDs {sorted(EXPECTED_PRODUCT_IDS)}, got {sorted(found)}")
        return self
