"""Pure quantitative insurance & annuity product landscape model for Study 03."""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass
from typing import Any

from decision_lab.schemas.spia_product_landscape import PayoffStrategyId, ProductCategoryId, ProductId
from decision_lab.studies.spia_annuities import citations as cit

PAYOFF_GRID_MIN, PAYOFF_GRID_STEP, PAYOFF_GRID_POINTS = -0.40, 0.02, 41
HISTORICAL_START_YEAR, HISTORICAL_END_YEAR, ROLLING_HORIZON_YEARS = 1928, 2025, 10
INITIAL_BACKTEST_WEALTH = 100_000.0
DEFAULT_DIVIDEND_YIELD_MODERN, DEFAULT_DIVIDEND_YIELD_LONG_RUN = 0.015, 0.034
DEFAULT_INDEX_EXPENSE_RATIO, DEFAULT_NOMINAL_BOND_YIELD = 0.0005, 0.0425
DEFAULT_RILA_BUFFER, DEFAULT_RILA_CAP = 0.10, 0.16
DEFAULT_FIA_FLOOR, DEFAULT_FIA_CAP = 0.0, 0.085


def _pcts(raw: str) -> tuple[float, ...]:
    return tuple(float(tok) / 100.0 for tok in raw.split())


# Exact Aswath Damodaran (NYU Stern, Jan. 5, 2026) annual nominal U.S. returns, 1928-2025 (98 yrs).
HISTORICAL_SP500_TOTAL_RETURNS = _pcts(
    "43.81 -8.30 -25.12 -43.84 -8.64 49.98 -1.19 46.74 31.94 -35.34 29.28 -1.10 -10.67 -12.77 19.17 "
    "25.06 19.03 35.82 -8.43 5.20 5.70 18.30 30.81 23.68 18.15 -1.21 52.56 32.60 7.44 -10.46 "
    "43.72 12.06 0.34 26.64 -8.81 22.61 16.42 12.40 -9.97 23.80 10.81 -8.24 3.56 14.22 18.76 "
    "-14.31 -25.90 37.00 23.83 -6.98 6.51 18.52 31.74 -4.70 20.42 22.34 6.15 31.24 18.49 5.81 "
    "16.54 31.48 -3.06 30.23 7.49 9.97 1.33 37.20 22.68 33.10 28.34 20.89 -9.03 -11.85 -21.97 "
    "28.36 10.74 4.83 15.61 5.48 -36.55 25.94 14.82 2.10 15.89 32.15 13.52 1.38 11.77 21.61 "
    "-4.23 31.21 18.02 28.47 -18.04 26.06 24.88 17.78"
)
HISTORICAL_TBOND_10Y_RETURNS = _pcts(
    "0.84 4.20 4.54 -2.56 8.79 1.86 7.96 4.47 5.02 1.38 4.21 4.41 5.40 -2.02 2.29 "
    "2.49 2.58 3.80 3.13 0.92 1.95 4.66 0.43 -0.30 2.27 4.14 3.29 -1.34 -2.26 6.80 "
    "-2.10 -2.65 11.64 2.06 5.69 1.68 3.73 0.72 2.91 -1.58 3.27 -5.01 16.75 9.79 2.82 "
    "3.66 1.99 3.61 15.98 1.29 -0.78 0.67 -2.99 8.20 32.81 3.20 13.73 25.71 24.28 -4.96 "
    "8.22 17.69 6.24 15.00 9.36 14.21 -8.04 23.48 1.43 9.94 14.92 -8.25 16.66 5.57 15.12 "
    "0.38 4.49 2.87 1.96 10.21 20.10 -11.12 8.46 16.04 2.97 -9.10 10.75 1.28 0.69 2.80 "
    "-0.02 9.64 11.33 -4.42 -17.83 3.88 -1.64 7.80"
)


@dataclass(frozen=True)
class PayoffAssumptions:
    """Representative late-2026 market terms for 1-year payoff and historical backtest models."""

    dividend_yield_modern: float = DEFAULT_DIVIDEND_YIELD_MODERN
    dividend_yield_historical_avg: float = DEFAULT_DIVIDEND_YIELD_LONG_RUN
    index_expense_ratio: float = DEFAULT_INDEX_EXPENSE_RATIO
    rila_buffer: float = DEFAULT_RILA_BUFFER
    rila_cap: float = DEFAULT_RILA_CAP
    fia_floor: float = DEFAULT_FIA_FLOOR
    fia_cap: float = DEFAULT_FIA_CAP
    nominal_bond_yield: float = DEFAULT_NOMINAL_BOND_YIELD


DEFAULT_PAYOFF_ASSUMPTIONS = PayoffAssumptions()


@dataclass(frozen=True)
class PayoffCurveResult:
    """Exact 1-year net return curves across the -40% to +40% S&P 500 total return grid."""

    sp500_total_return: tuple[float, ...]
    index_fund: tuple[float, ...]
    rila_10_buffer: tuple[float, ...]
    fia_0_floor: tuple[float, ...]
    fixed_treasury: tuple[float, ...]


@dataclass(frozen=True)
class HistoricalBacktestMetrics:
    """Empirical 1928-2025 summary statistics for one market or wrapper strategy."""

    strategy_id: PayoffStrategyId
    label: str
    cagr: float
    avg_annual_return: float
    worst_1yr_return: float
    best_1yr_return: float
    pct_negative_years: float
    median_10yr_ending_value: float
    worst_10yr_ending_value: float


@dataclass(frozen=True)
class MarketSalesSegmentEntry:
    """Single U.S. retail annuity market sales segment from LIMRA 2025 final results."""

    id: str
    label: str
    sales_billions: float
    share_pct: float
    is_pure_longevity_pool: bool


@dataclass(frozen=True)
class ProductCatalogEntry:
    """Structured factual profile for one insurance or annuity product class."""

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
    citation_ids: tuple[str, ...]


LIMRA_2025_TOTAL_SALES_BILLIONS = 464.1
LIMRA_2025_SEGMENTS: tuple[MarketSalesSegmentEntry, ...] = (
    MarketSalesSegmentEntry("fixed_rate_deferred", "Fixed-Rate Deferred (MYGA)", 165.3, 35.6, False),
    MarketSalesSegmentEntry("fia", "Fixed Indexed Annuities (FIA)", 127.9, 27.6, False),
    MarketSalesSegmentEntry("rila", "Registered Index-Linked (RILA)", 79.5, 17.1, False),
    MarketSalesSegmentEntry("traditional_va", "Traditional Variable Annuities", 63.1, 13.6, False),
    MarketSalesSegmentEntry("spia", "Immediate Annuities (SPIA)", 14.4, 3.1, True),
    MarketSalesSegmentEntry("dia", "Deferred Income Annuities (DIA)", 4.8, 1.0, True),
    MarketSalesSegmentEntry("structured_other", "Structured Settlements & Other", 9.1, 2.0, False),
)


def _ids(raw: str) -> tuple[str, ...]:
    return tuple(raw.split())


PRODUCT_CATALOG: tuple[ProductCatalogEntry, ...] = (
    ProductCatalogEntry(
        id="spia",
        name="Single Premium Immediate Annuity (SPIA)",
        short_name="Immediate Annuity (SPIA)",
        category="pure_longevity_pool",
        risk_pooled="Outliving savings (longevity risk).",
        pooling_mechanism="Mortality credits pool unused principal from early decedents to pay survivors.",
        liquidity_lock="Irrevocable lump sum; no cash surrender value once checks start.",
        typical_cost_or_drag="~5% insurer load plus ~10% adverse selection for average health; 0% annual fee.",
        best_fit="Healthy retirees after delaying Social Security who want higher guaranteed income.",
        main_tradeoff="Surrenders liquidity and heirs' principal on life-only quotes; mostly fixed nominal.",
        citation_ids=_ids("mitchell_et_al_1999 poterba_solomon_2025 sec_annuities_guide limra_2025_annuity_sales"),
    ),
    ProductCatalogEntry(
        id="term_life",
        name="Term Life Insurance",
        short_name="Term Life",
        category="pure_mortality_pool",
        risk_pooled="Dying too soon while dependents need income (mortality risk).",
        pooling_mechanism="Actuarial mirror of an immediate annuity, pooling survivor premiums for early deaths.",
        liquidity_lock="None; cancel anytime with zero surrender fee or cash value.",
        typical_cost_or_drag=(
            "Pure mortality pricing (~$34-$40/mo illustrative 2026 quotes, healthy 35-yr-old, $500k, 20-yr term)."
        ),
        best_fit="Working households with dependents, a mortgage, or finite obligations.",
        main_tradeoff="Pays nothing if you outlive the term, keeping pure coverage cheap.",
        citation_ids=("yaari_1965", "naic_life_insurance"),
    ),
    ProductCatalogEntry(
        id="whole_life",
        name="Whole / Permanent Life Insurance",
        short_name="Whole Life",
        category="bundled_life_wrapper",
        risk_pooled="Permanent death benefit bundled with low-yield cash value.",
        pooling_mechanism="Mixes lifetime mortality charges with bond-like savings in one contract.",
        liquidity_lock="Slow cash buildup; ~25% lapse within 3 years and 40% within 10 years.",
        typical_cost_or_drag=(
            "10x-14x term ($490-$545/mo illustrative 2026 quotes at 35 for $500k); 50%-100%+ yr-1 commission."
        ),
        best_fit="Estate-tax liquidity or permanent special-needs funding after maxing tax shelters.",
        main_tradeoff="Heavy upfront commissions make buy-term-and-invest-the-difference cheaper for most.",
        citation_ids=("naic_life_insurance", "gottlieb_smetters_2021"),
    ),
    ProductCatalogEntry(
        id="fia",
        name="Fixed Indexed Annuity (FIA)",
        short_name="Fixed Indexed (FIA)",
        category="indexed_annuity_wrapper",
        risk_pooled="0% annual principal floor, not equity growth or longevity pooling.",
        pooling_mechanism="Bonds fund index call options; optional guaranteed-income riders charge extra fees.",
        liquidity_lock="7-10 year surrender schedule (usually 10%/yr penalty-free withdrawal).",
        typical_cost_or_drag="0% base fee, omits dividends, caps gains (~8.5%), resets yearly; +1%-1.5% rider.",
        best_fit="Conservative savers comparing against CDs or fixed-rate annuities over a full term.",
        main_tradeoff="Delivers bond-like compounding (~5.4%/yr historically) while locking principal for years.",
        citation_ids=_ids(
            "sec_indexed_annuities_bulletin finra_indexed_annuities "
            "limra_2025_annuity_sales damodaran_histret_2026"
        ),
    ),
    ProductCatalogEntry(
        id="rila",
        name="Registered Index-Linked Annuity (RILA)",
        short_name="Buffer Annuity (RILA)",
        category="indexed_annuity_wrapper",
        risk_pooled="First 10% of annual market loss buffered in exchange for capped rallies.",
        pooling_mechanism="Pairs a capped call with a short put, leaving deep crash risk on the buyer.",
        liquidity_lock="Typical 6-year surrender period plus Interim Value Adjustments on early exit.",
        typical_cost_or_drag="0% explicit contract fee; omits dividends, caps upside (~16%), resets yearly.",
        best_fit="Investors near retirement who want a narrow buffer and accept crash tail risk.",
        main_tradeoff="Still loses -21% on a -30% total-return drop while trailing an index by ~2.9 pts/yr.",
        citation_ids=_ids(
            "sec_indexed_annuities_bulletin sec_rila_rule_2024 finra_2025_oversight_annuities "
            "limra_2025_annuity_sales damodaran_histret_2026"
        ),
    ),
    ProductCatalogEntry(
        id="variable_annuity",
        name="Variable Annuity (VA)",
        short_name="Variable Annuity",
        category="market_annuity_wrapper",
        risk_pooled="Market subaccounts in a tax-deferred wrapper; optional paid income riders.",
        pooling_mechanism="Buyer bears full market risk; lifetime income requires an extra-fee guarantee rider.",
        liquidity_lock="Typical 6-8 year surrender schedule plus 10% IRS penalty on gains before 59.5.",
        typical_cost_or_drag="~2.2%-2.5%/yr base fees, ~3.0%-3.75%/yr with income rider; 3%-8% commissions.",
        best_fit="Rarely optimal; at best, fee-only low-cost contracts after maxing tax-advantaged accounts.",
        main_tradeoff="Compounding 2.5%-3.5% annual fees and ordinary-income taxes erode tax deferral.",
        citation_ids=_ids(
            "sec_variable_annuities_guide egan_ge_tang_2022 "
            "finra_2025_oversight_annuities limra_2025_annuity_sales"
        ),
    ),
)


def price_return_from_total_return(total_return: float, dividend_yield: float) -> float:
    """Strip reinvested dividend yield from an annual total return to recover index price return."""
    return (1.0 + total_return) / (1.0 + dividend_yield) - 1.0


def index_fund_net_return(total_return: float, expense_ratio: float = DEFAULT_INDEX_EXPENSE_RATIO) -> float:
    """Net 1-year total return for a low-cost S&P 500 index fund including dividends."""
    return total_return - expense_ratio


def rila_buffer_net_return(
    total_return: float,
    *,
    dividend_yield: float = DEFAULT_DIVIDEND_YIELD_MODERN,
    buffer: float = DEFAULT_RILA_BUFFER,
    cap: float = DEFAULT_RILA_CAP,
) -> float:
    """Net 1-year credited return for a price-return RILA with downside buffer and upside cap."""
    price_ret = price_return_from_total_return(total_return, dividend_yield)
    return min(price_ret, cap) if price_ret >= 0.0 else min(0.0, price_ret + buffer)


def fia_floor_net_return(
    total_return: float,
    *,
    dividend_yield: float = DEFAULT_DIVIDEND_YIELD_MODERN,
    floor: float = DEFAULT_FIA_FLOOR,
    cap: float = DEFAULT_FIA_CAP,
) -> float:
    """Net 1-year credited return for a price-return FIA with annual floor and upside cap."""
    price_ret = price_return_from_total_return(total_return, dividend_yield)
    return max(floor, min(price_ret, cap))


def build_payoff_curve(assumptions: PayoffAssumptions = DEFAULT_PAYOFF_ASSUMPTIONS) -> PayoffCurveResult:
    """Compute exact 1-year net returns across the 41-point -40% to +40% S&P 500 total return grid."""
    grid = tuple(round(PAYOFF_GRID_MIN + PAYOFF_GRID_STEP * i, 4) for i in range(PAYOFF_GRID_POINTS))
    div, buf, rc = assumptions.dividend_yield_modern, assumptions.rila_buffer, assumptions.rila_cap
    fl, fc = assumptions.fia_floor, assumptions.fia_cap
    return PayoffCurveResult(
        sp500_total_return=grid,
        index_fund=tuple(index_fund_net_return(r, assumptions.index_expense_ratio) for r in grid),
        rila_10_buffer=tuple(rila_buffer_net_return(r, dividend_yield=div, buffer=buf, cap=rc) for r in grid),
        fia_0_floor=tuple(fia_floor_net_return(r, dividend_yield=div, floor=fl, cap=fc) for r in grid),
        fixed_treasury=tuple(assumptions.nominal_bond_yield for _ in grid),
    )


def _cagr(returns: tuple[float, ...]) -> float:
    return math.exp(sum(math.log(1.0 + r) for r in returns) / len(returns)) - 1.0


def _summarize_return_series(
    strategy_id: PayoffStrategyId, label: str, returns: tuple[float, ...]
) -> HistoricalBacktestMetrics:
    """Compute CAGR, average, extremes, loss frequency, and rolling 10-year ending wealth stats."""
    n = len(returns)
    rolling_10yr = [
        math.prod(1.0 + returns[s + j] for j in range(ROLLING_HORIZON_YEARS)) * INITIAL_BACKTEST_WEALTH
        for s in range(n - ROLLING_HORIZON_YEARS + 1)
    ]
    return HistoricalBacktestMetrics(
        strategy_id=strategy_id,
        label=label,
        cagr=_cagr(returns),
        avg_annual_return=sum(returns) / n,
        worst_1yr_return=min(returns),
        best_1yr_return=max(returns),
        pct_negative_years=sum(1 for r in returns if r < 0.0) / n,
        median_10yr_ending_value=float(statistics.median(rolling_10yr)),
        worst_10yr_ending_value=min(rolling_10yr),
    )


def evaluate_historical_backtest(
    assumptions: PayoffAssumptions = DEFAULT_PAYOFF_ASSUMPTIONS,
) -> tuple[tuple[HistoricalBacktestMetrics, ...], float, float]:
    """Evaluate all 4 strategies over Damodaran 1928-2025 returns plus long-run dividend sensitivity."""
    sp = HISTORICAL_SP500_TOTAL_RETURNS
    div_mod, div_lr = assumptions.dividend_yield_modern, assumptions.dividend_yield_historical_avg
    buf, rc, fl, fc = assumptions.rila_buffer, assumptions.rila_cap, assumptions.fia_floor, assumptions.fia_cap

    idx_rets = tuple(index_fund_net_return(r, assumptions.index_expense_ratio) for r in sp)
    rila_rets = tuple(rila_buffer_net_return(r, dividend_yield=div_mod, buffer=buf, cap=rc) for r in sp)
    fia_rets = tuple(fia_floor_net_return(r, dividend_yield=div_mod, floor=fl, cap=fc) for r in sp)
    rila_lr = tuple(rila_buffer_net_return(r, dividend_yield=div_lr, buffer=buf, cap=rc) for r in sp)
    fia_lr = tuple(fia_floor_net_return(r, dividend_yield=div_lr, floor=fl, cap=fc) for r in sp)

    rila_lbl = f"RILA ({round(buf * 100):.0f}% Buffer, {round(rc * 100):.0f}% Cap)"
    rows = (
        _summarize_return_series("index_fund", "S&P 500 Index Fund (0.05% fee)", idx_rets),
        _summarize_return_series("rila_10_buffer", rila_lbl, rila_rets),
        _summarize_return_series("fia_0_floor", f"FIA (0% Floor, {fc * 100:.1f}% Cap)", fia_rets),
        _summarize_return_series("fixed_treasury", "10-Year U.S. Treasury", HISTORICAL_TBOND_10Y_RETURNS),
    )
    return rows, _cagr(rila_lr), _cagr(fia_lr)


def build_product_landscape(assumptions: PayoffAssumptions = DEFAULT_PAYOFF_ASSUMPTIONS) -> dict[str, Any]:
    """Build the contract-validated JSON-ready product landscape section for Study 03."""
    curve = build_payoff_curve(assumptions)
    backtest_rows, rila_cagr_lr, fia_cagr_lr = evaluate_historical_backtest(assumptions)
    n_years = len(HISTORICAL_SP500_TOTAL_RETURNS)
    wealth_keys = {"median_10yr_ending_value", "worst_10yr_ending_value"}
    serialized_rows = [
        {k: round(v, 0 if k in wealth_keys else 4) if isinstance(v, float) else v for k, v in asdict(r).items()}
        for r in backtest_rows
    ]
    return {
        "payoff_assumptions": {
            **asdict(assumptions),
            "note": (
                "1-year curves strip a modern 1.5% S&P 500 dividend yield from FIA and RILA price-return "
                "formulas using late-2026 caps (16% RILA, 8.5% FIA). Long-run 1950-2025 dividend drag "
                "averaged ~3.4%/yr, and carriers reset caps annually."
            ),
        },
        "payoff_curve": {k: [round(v, 4) for v in vals] for k, vals in asdict(curve).items()},
        "historical_backtest": {
            "start_year": HISTORICAL_START_YEAR,
            "end_year": HISTORICAL_END_YEAR,
            "n_years": n_years,
            "n_rolling_10yr_windows": n_years - ROLLING_HORIZON_YEARS + 1,
            "initial_investment": INITIAL_BACKTEST_WEALTH,
            "dividend_yield_assumed": assumptions.dividend_yield_modern,
            "rila_cagr_at_long_run_dividend_yield": round(rila_cagr_lr, 4),
            "fia_cagr_at_long_run_dividend_yield": round(fia_cagr_lr, 4),
            "source_label": "Damodaran (NYU Stern), S&P 500 & 10-Year Treasury Annual Returns, 1928-2025",
            "methodology_note": (
                "Applies late-2026 caps (16% RILA, 8.5% FIA) and 1.5% modern dividend omission across 98 "
                "years of S&P 500 returns vs. 10-Year Treasuries. At the ~3.4% long-run dividend yield, "
                f"RILA CAGR falls to {rila_cagr_lr * 100:.2f}% and FIA CAGR to {fia_cagr_lr * 100:.2f}%."
            ),
            "strategies": serialized_rows,
        },
        "market_sales_mix": {
            "year": 2025,
            "source_label": "LIMRA Final Full-Year 2025 U.S. Retail Annuity Sales (Mar. 2026)",
            "citation_id": cit.LIMRA_2025_ANNUITY_SALES.id,
            "total_sales_billions": LIMRA_2025_TOTAL_SALES_BILLIONS,
            "spia_share_pct": 3.1,
            "income_annuity_share_pct": 4.1,
            "indexed_share_pct": 44.7,
            "indexed_and_variable_share_pct": 58.3,
            "segments": [asdict(seg) for seg in LIMRA_2025_SEGMENTS],
        },
        "products": [{**asdict(p), "citation_ids": list(p.citation_ids)} for p in PRODUCT_CATALOG],
        "citation_ids": [c.id for c in cit.PRODUCT_LANDSCAPE_CITATIONS],
    }
