//! Pure quantitative insurance & annuity product landscape model for Study 03.
//! Mirrors Python `spia_annuities/product_landscape.py` verbatim.

use serde::{Deserialize, Serialize};

use crate::spia::citations::{LIMRA_2025_ANNUITY_SALES, PRODUCT_LANDSCAPE_CITATIONS};

pub const PAYOFF_GRID_MIN: f64 = -0.40;
pub const PAYOFF_GRID_STEP: f64 = 0.02;
pub const PAYOFF_GRID_POINTS: usize = 41;
pub const HISTORICAL_START_YEAR: u16 = 1928;
pub const HISTORICAL_END_YEAR: u16 = 2025;
pub const ROLLING_HORIZON_YEARS: usize = 10;
pub const INITIAL_BACKTEST_WEALTH: f64 = 100_000.0;
pub const DEFAULT_DIVIDEND_YIELD_MODERN: f64 = 0.015;
pub const DEFAULT_DIVIDEND_YIELD_LONG_RUN: f64 = 0.034;
pub const DEFAULT_INDEX_EXPENSE_RATIO: f64 = 0.0005;
pub const DEFAULT_NOMINAL_BOND_YIELD: f64 = 0.0425;
pub const DEFAULT_RILA_BUFFER: f64 = 0.10;
pub const DEFAULT_RILA_CAP: f64 = 0.16;
pub const DEFAULT_FIA_FLOOR: f64 = 0.0;
pub const DEFAULT_FIA_CAP: f64 = 0.085;
pub const LIMRA_2025_TOTAL_SALES_BILLIONS: f64 = 464.1;

/// Exact Damodaran (NYU Stern, Jan. 2026) annual nominal S&P 500 total returns, 1928–2025 (98 yrs).
#[rustfmt::skip]
pub const HISTORICAL_SP500_TOTAL_RETURNS: [f64; 98] = [
    0.4381, -0.0830, -0.2512, -0.4384, -0.0864, 0.4998, -0.0119, 0.4674, 0.3194, -0.3534,
    0.2928, -0.0110, -0.1067, -0.1277, 0.1917, 0.2506, 0.1903, 0.3582, -0.0843, 0.0520,
    0.0570, 0.1830, 0.3081, 0.2368, 0.1815, -0.0121, 0.5256, 0.3260, 0.0744, -0.1046,
    0.4372, 0.1206, 0.0034, 0.2664, -0.0881, 0.2261, 0.1642, 0.1240, -0.0997, 0.2380,
    0.1081, -0.0824, 0.0356, 0.1422, 0.1876, -0.1431, -0.2590, 0.3700, 0.2383, -0.0698,
    0.0651, 0.1852, 0.3174, -0.0470, 0.2042, 0.2234, 0.0615, 0.3124, 0.1849, 0.0581,
    0.1654, 0.3148, -0.0306, 0.3023, 0.0749, 0.0997, 0.0133, 0.3720, 0.2268, 0.3310,
    0.2834, 0.2089, -0.0903, -0.1185, -0.2197, 0.2836, 0.1074, 0.0483, 0.1561, 0.0548,
    -0.3655, 0.2594, 0.1482, 0.0210, 0.1589, 0.3215, 0.1352, 0.0138, 0.1177, 0.2161,
    -0.0423, 0.3121, 0.1802, 0.2847, -0.1804, 0.2606, 0.2488, 0.1778,
];

/// Exact Damodaran (NYU Stern, Jan. 2026) annual nominal 10-Yr Treasury returns, 1928–2025 (98 yrs).
#[rustfmt::skip]
pub const HISTORICAL_TBOND_10Y_RETURNS: [f64; 98] = [
    0.0084, 0.0420, 0.0454, -0.0256, 0.0879, 0.0186, 0.0796, 0.0447, 0.0502, 0.0138,
    0.0421, 0.0441, 0.0540, -0.0202, 0.0229, 0.0249, 0.0258, 0.0380, 0.0313, 0.0092,
    0.0195, 0.0466, 0.0043, -0.0030, 0.0227, 0.0414, 0.0329, -0.0134, -0.0226, 0.0680,
    -0.0210, -0.0265, 0.1164, 0.0206, 0.0569, 0.0168, 0.0373, 0.0072, 0.0291, -0.0158,
    0.0327, -0.0501, 0.1675, 0.0979, 0.0282, 0.0366, 0.0199, 0.0361, 0.1598, 0.0129,
    -0.0078, 0.0067, -0.0299, 0.0820, 0.3281, 0.0320, 0.1373, 0.2571, 0.2428, -0.0496,
    0.0822, 0.1769, 0.0624, 0.1500, 0.0936, 0.1421, -0.0804, 0.2348, 0.0143, 0.0994,
    0.1492, -0.0825, 0.1666, 0.0557, 0.1512, 0.0038, 0.0449, 0.0287, 0.0196, 0.1021,
    0.2010, -0.1112, 0.0846, 0.1604, 0.0297, -0.0910, 0.1075, 0.0128, 0.0069, 0.0280,
    -0.0002, 0.0964, 0.1133, -0.0442, -0.1783, 0.0388, -0.0164, 0.0780,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PayoffStrategyId {
    IndexFund,
    #[serde(rename = "rila_10_buffer")]
    Rila10Buffer,
    #[serde(rename = "fia_0_floor")]
    Fia0Floor,
    FixedTreasury,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ProductId {
    Spia,
    TermLife,
    WholeLife,
    Fia,
    Rila,
    VariableAnnuity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ProductCategoryId {
    PureLongevityPool,
    PureMortalityPool,
    BundledLifeWrapper,
    IndexedAnnuityWrapper,
    MarketAnnuityWrapper,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PayoffModelAssumptions {
    pub dividend_yield_modern: f64,
    pub dividend_yield_historical_avg: f64,
    pub index_expense_ratio: f64,
    pub rila_buffer: f64,
    pub rila_cap: f64,
    pub fia_floor: f64,
    pub fia_cap: f64,
    pub nominal_bond_yield: f64,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PayoffCurveColumns {
    pub sp500_total_return: Vec<f64>,
    pub index_fund: Vec<f64>,
    pub rila_10_buffer: Vec<f64>,
    pub fia_0_floor: Vec<f64>,
    pub fixed_treasury: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HistoricalBacktestRow {
    pub strategy_id: PayoffStrategyId,
    pub label: String,
    pub cagr: f64,
    pub avg_annual_return: f64,
    pub worst_1yr_return: f64,
    pub best_1yr_return: f64,
    pub pct_negative_years: f64,
    pub median_10yr_ending_value: f64,
    pub worst_10yr_ending_value: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HistoricalBacktestSection {
    pub start_year: u16,
    pub end_year: u16,
    pub n_years: usize,
    pub n_rolling_10yr_windows: usize,
    pub initial_investment: f64,
    pub dividend_yield_assumed: f64,
    pub rila_cagr_at_long_run_dividend_yield: f64,
    pub fia_cagr_at_long_run_dividend_yield: f64,
    pub source_label: String,
    pub methodology_note: String,
    pub strategies: Vec<HistoricalBacktestRow>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MarketSalesSegment {
    pub id: String,
    pub label: String,
    pub sales_billions: f64,
    pub share_pct: f64,
    pub is_pure_longevity_pool: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MarketSalesMixSection {
    pub year: u16,
    pub source_label: String,
    pub citation_id: String,
    pub total_sales_billions: f64,
    pub spia_share_pct: f64,
    pub income_annuity_share_pct: f64,
    pub indexed_share_pct: f64,
    pub indexed_and_variable_share_pct: f64,
    pub segments: Vec<MarketSalesSegment>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ProductComparisonEntry {
    pub id: ProductId,
    pub name: String,
    pub short_name: String,
    pub category: ProductCategoryId,
    pub risk_pooled: String,
    pub pooling_mechanism: String,
    pub liquidity_lock: String,
    pub typical_cost_or_drag: String,
    pub best_fit: String,
    pub main_tradeoff: String,
    pub citation_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ProductLandscapeSection {
    pub payoff_assumptions: PayoffModelAssumptions,
    pub payoff_curve: PayoffCurveColumns,
    pub historical_backtest: HistoricalBacktestSection,
    pub market_sales_mix: MarketSalesMixSection,
    pub products: Vec<ProductComparisonEntry>,
    pub citation_ids: Vec<String>,
}

#[inline]
fn round4(v: f64) -> f64 {
    (v * 10_000.0).round_ties_even() / 10_000.0
}

#[must_use]
pub fn price_return_from_total_return(total_return: f64, dividend_yield: f64) -> f64 {
    (1.0 + total_return) / (1.0 + dividend_yield) - 1.0
}

#[must_use]
pub fn rila_buffer_net_return(
    total_return: f64,
    dividend_yield: f64,
    buffer: f64,
    cap: f64,
) -> f64 {
    let price_ret = price_return_from_total_return(total_return, dividend_yield);
    if price_ret >= 0.0 {
        price_ret.min(cap)
    } else {
        (price_ret + buffer).min(0.0)
    }
}

#[must_use]
pub fn fia_floor_net_return(total_return: f64, dividend_yield: f64, floor: f64, cap: f64) -> f64 {
    let price_ret = price_return_from_total_return(total_return, dividend_yield);
    price_ret.min(cap).max(floor)
}

fn cagr(returns: &[f64]) -> f64 {
    (returns.iter().map(|&r| (1.0 + r).ln()).sum::<f64>() / returns.len() as f64).exp() - 1.0
}

fn summarize_returns(
    strategy_id: PayoffStrategyId,
    label: String,
    returns: &[f64],
) -> HistoricalBacktestRow {
    let n = returns.len();
    let mut rolling: Vec<f64> = (0..=(n - ROLLING_HORIZON_YEARS))
        .map(|s| {
            returns[s..s + ROLLING_HORIZON_YEARS]
                .iter()
                .fold(INITIAL_BACKTEST_WEALTH, |acc, &r| acc * (1.0 + r))
        })
        .collect();
    rolling.sort_by(|a, b| a.total_cmp(b));
    let mid = rolling.len() / 2;
    let median = if rolling.len() % 2 == 1 {
        rolling[mid]
    } else {
        0.5 * (rolling[mid - 1] + rolling[mid])
    };
    let worst_10yr = rolling[0];
    let worst_1yr = returns.iter().copied().fold(f64::INFINITY, f64::min);
    let best_1yr = returns.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let pct_neg = returns.iter().filter(|&&r| r < 0.0).count() as f64 / n as f64;
    HistoricalBacktestRow {
        strategy_id,
        label,
        cagr: round4(cagr(returns)),
        avg_annual_return: round4(returns.iter().sum::<f64>() / n as f64),
        worst_1yr_return: round4(worst_1yr),
        best_1yr_return: round4(best_1yr),
        pct_negative_years: round4(pct_neg),
        median_10yr_ending_value: median.round_ties_even(),
        worst_10yr_ending_value: worst_10yr.round_ties_even(),
    }
}

/// Build the complete deterministic Study 03 Product Landscape bundle section.
#[must_use]
pub fn build_product_landscape() -> ProductLandscapeSection {
    let grid: Vec<f64> = (0..PAYOFF_GRID_POINTS)
        .map(|i| round4(PAYOFF_GRID_MIN + PAYOFF_GRID_STEP * i as f64))
        .collect();
    let payoff_curve = PayoffCurveColumns {
        index_fund: grid
            .iter()
            .map(|&r| round4(r - DEFAULT_INDEX_EXPENSE_RATIO))
            .collect(),
        rila_10_buffer: grid
            .iter()
            .map(|&r| {
                round4(rila_buffer_net_return(
                    r,
                    DEFAULT_DIVIDEND_YIELD_MODERN,
                    DEFAULT_RILA_BUFFER,
                    DEFAULT_RILA_CAP,
                ))
            })
            .collect(),
        fia_0_floor: grid
            .iter()
            .map(|&r| {
                round4(fia_floor_net_return(
                    r,
                    DEFAULT_DIVIDEND_YIELD_MODERN,
                    DEFAULT_FIA_FLOOR,
                    DEFAULT_FIA_CAP,
                ))
            })
            .collect(),
        fixed_treasury: vec![round4(DEFAULT_NOMINAL_BOND_YIELD); PAYOFF_GRID_POINTS],
        sp500_total_return: grid,
    };

    let idx_rets: Vec<f64> = HISTORICAL_SP500_TOTAL_RETURNS
        .iter()
        .map(|&r| r - DEFAULT_INDEX_EXPENSE_RATIO)
        .collect();
    let rila_rets: Vec<f64> = HISTORICAL_SP500_TOTAL_RETURNS
        .iter()
        .map(|&r| {
            rila_buffer_net_return(
                r,
                DEFAULT_DIVIDEND_YIELD_MODERN,
                DEFAULT_RILA_BUFFER,
                DEFAULT_RILA_CAP,
            )
        })
        .collect();
    let fia_rets: Vec<f64> = HISTORICAL_SP500_TOTAL_RETURNS
        .iter()
        .map(|&r| {
            fia_floor_net_return(
                r,
                DEFAULT_DIVIDEND_YIELD_MODERN,
                DEFAULT_FIA_FLOOR,
                DEFAULT_FIA_CAP,
            )
        })
        .collect();
    let rila_lr: Vec<f64> = HISTORICAL_SP500_TOTAL_RETURNS
        .iter()
        .map(|&r| {
            rila_buffer_net_return(
                r,
                DEFAULT_DIVIDEND_YIELD_LONG_RUN,
                DEFAULT_RILA_BUFFER,
                DEFAULT_RILA_CAP,
            )
        })
        .collect();
    let fia_lr: Vec<f64> = HISTORICAL_SP500_TOTAL_RETURNS
        .iter()
        .map(|&r| {
            fia_floor_net_return(
                r,
                DEFAULT_DIVIDEND_YIELD_LONG_RUN,
                DEFAULT_FIA_FLOOR,
                DEFAULT_FIA_CAP,
            )
        })
        .collect();
    let rila_cagr_lr = cagr(&rila_lr);
    let fia_cagr_lr = cagr(&fia_lr);
    let n_years = HISTORICAL_SP500_TOTAL_RETURNS.len();

    let historical_backtest = HistoricalBacktestSection {
        start_year: HISTORICAL_START_YEAR,
        end_year: HISTORICAL_END_YEAR,
        n_years,
        n_rolling_10yr_windows: n_years - ROLLING_HORIZON_YEARS + 1,
        initial_investment: INITIAL_BACKTEST_WEALTH,
        dividend_yield_assumed: DEFAULT_DIVIDEND_YIELD_MODERN,
        rila_cagr_at_long_run_dividend_yield: round4(rila_cagr_lr),
        fia_cagr_at_long_run_dividend_yield: round4(fia_cagr_lr),
        source_label: "Damodaran (NYU Stern), S&P 500 & 10-Year Treasury Annual Returns, 1928-2025".to_string(),
        methodology_note: format!(
            "Applies late-2026 caps (16% RILA, 8.5% FIA) and 1.5% modern dividend omission across 98 years of S&P 500 returns vs. 10-Year Treasuries. At the ~3.4% long-run dividend yield, RILA CAGR falls to {:.2}% and FIA CAGR to {:.2}%.",
            rila_cagr_lr * 100.0,
            fia_cagr_lr * 100.0
        ),
        strategies: vec![
            summarize_returns(PayoffStrategyId::IndexFund, "S&P 500 Index Fund (0.05% fee)".to_string(), &idx_rets),
            summarize_returns(PayoffStrategyId::Rila10Buffer, "RILA (10% Buffer, 16% Cap)".to_string(), &rila_rets),
            summarize_returns(PayoffStrategyId::Fia0Floor, "FIA (0% Floor, 8.5% Cap)".to_string(), &fia_rets),
            summarize_returns(PayoffStrategyId::FixedTreasury, "10-Year U.S. Treasury".to_string(), &HISTORICAL_TBOND_10Y_RETURNS),
        ],
    };

    let seg = |id: &str, label: &str, sales: f64, share: f64, pure: bool| MarketSalesSegment {
        id: id.to_string(),
        label: label.to_string(),
        sales_billions: sales,
        share_pct: share,
        is_pure_longevity_pool: pure,
    };
    let market_sales_mix = MarketSalesMixSection {
        year: 2025,
        source_label: "LIMRA Final Full-Year 2025 U.S. Retail Annuity Sales (Mar. 2026)"
            .to_string(),
        citation_id: LIMRA_2025_ANNUITY_SALES.id.to_string(),
        total_sales_billions: LIMRA_2025_TOTAL_SALES_BILLIONS,
        spia_share_pct: 3.1,
        income_annuity_share_pct: 4.1,
        indexed_share_pct: 44.7,
        indexed_and_variable_share_pct: 58.3,
        segments: vec![
            seg(
                "fixed_rate_deferred",
                "Fixed-Rate Deferred (MYGA)",
                165.3,
                35.6,
                false,
            ),
            seg("fia", "Fixed Indexed Annuities (FIA)", 127.9, 27.6, false),
            seg("rila", "Registered Index-Linked (RILA)", 79.5, 17.1, false),
            seg(
                "traditional_va",
                "Traditional Variable Annuities",
                63.1,
                13.6,
                false,
            ),
            seg("spia", "Immediate Annuities (SPIA)", 14.4, 3.1, true),
            seg("dia", "Deferred Income Annuities (DIA)", 4.8, 1.0, true),
            seg(
                "structured_other",
                "Structured Settlements & Other",
                9.1,
                2.0,
                false,
            ),
        ],
    };

    ProductLandscapeSection {
        payoff_assumptions: PayoffModelAssumptions {
            dividend_yield_modern: DEFAULT_DIVIDEND_YIELD_MODERN,
            dividend_yield_historical_avg: DEFAULT_DIVIDEND_YIELD_LONG_RUN,
            index_expense_ratio: DEFAULT_INDEX_EXPENSE_RATIO,
            rila_buffer: DEFAULT_RILA_BUFFER,
            rila_cap: DEFAULT_RILA_CAP,
            fia_floor: DEFAULT_FIA_FLOOR,
            fia_cap: DEFAULT_FIA_CAP,
            nominal_bond_yield: DEFAULT_NOMINAL_BOND_YIELD,
            note: "1-year curves strip a modern 1.5% S&P 500 dividend yield from FIA and RILA price-return formulas using late-2026 caps (16% RILA, 8.5% FIA). Long-run 1950-2025 dividend drag averaged ~3.4%/yr, and carriers reset caps annually.".to_string(),
        },
        payoff_curve,
        historical_backtest,
        market_sales_mix,
        products: product_catalog(),
        citation_ids: PRODUCT_LANDSCAPE_CITATIONS.iter().map(|c| c.id.to_string()).collect(),
    }
}

fn product_catalog() -> Vec<ProductComparisonEntry> {
    let ids = |s: &str| s.split_whitespace().map(str::to_string).collect::<Vec<_>>();
    vec![
        ProductComparisonEntry {
            id: ProductId::Spia,
            name: "Single Premium Immediate Annuity (SPIA)".into(),
            short_name: "Immediate Annuity (SPIA)".into(),
            category: ProductCategoryId::PureLongevityPool,
            risk_pooled: "Outliving savings (longevity risk).".into(),
            pooling_mechanism: "Mortality credits pool unused principal from early decedents to pay survivors.".into(),
            liquidity_lock: "Irrevocable lump sum; no cash surrender value once checks start.".into(),
            typical_cost_or_drag: "~5% insurer load plus ~10% adverse selection for average health; 0% annual fee.".into(),
            best_fit: "Healthy retirees after delaying Social Security who want higher guaranteed income.".into(),
            main_tradeoff: "Surrenders liquidity and heirs' principal on life-only quotes; mostly fixed nominal.".into(),
            citation_ids: ids("mitchell_et_al_1999 poterba_solomon_2025 sec_annuities_guide limra_2025_annuity_sales"),
        },
        ProductComparisonEntry {
            id: ProductId::TermLife,
            name: "Term Life Insurance".into(),
            short_name: "Term Life".into(),
            category: ProductCategoryId::PureMortalityPool,
            risk_pooled: "Dying too soon while dependents need income (mortality risk).".into(),
            pooling_mechanism: "Actuarial mirror of an immediate annuity, pooling survivor premiums for early deaths.".into(),
            liquidity_lock: "None; cancel anytime with zero surrender fee or cash value.".into(),
            typical_cost_or_drag: "Pure mortality pricing (~$34-$40/mo illustrative 2026 quotes, healthy 35-yr-old, $500k, 20-yr term).".into(),
            best_fit: "Working households with dependents, a mortgage, or finite obligations.".into(),
            main_tradeoff: "Pays nothing if you outlive the term, keeping pure coverage cheap.".into(),
            citation_ids: ids("yaari_1965 naic_life_insurance"),
        },
        ProductComparisonEntry {
            id: ProductId::WholeLife,
            name: "Whole / Permanent Life Insurance".into(),
            short_name: "Whole Life".into(),
            category: ProductCategoryId::BundledLifeWrapper,
            risk_pooled: "Permanent death benefit bundled with low-yield cash value.".into(),
            pooling_mechanism: "Mixes lifetime mortality charges with bond-like savings in one contract.".into(),
            liquidity_lock: "Slow cash buildup; ~25% lapse within 3 years and 40% within 10 years.".into(),
            typical_cost_or_drag: "10x-14x term ($490-$545/mo illustrative 2026 quotes at 35 for $500k); 50%-100%+ yr-1 commission.".into(),
            best_fit: "Estate-tax liquidity or permanent special-needs funding after maxing tax shelters.".into(),
            main_tradeoff: "Heavy upfront commissions make buy-term-and-invest-the-difference cheaper for most.".into(),
            citation_ids: ids("naic_life_insurance gottlieb_smetters_2021"),
        },
        ProductComparisonEntry {
            id: ProductId::Fia,
            name: "Fixed Indexed Annuity (FIA)".into(),
            short_name: "Fixed Indexed (FIA)".into(),
            category: ProductCategoryId::IndexedAnnuityWrapper,
            risk_pooled: "0% annual principal floor, not equity growth or longevity pooling.".into(),
            pooling_mechanism: "Bonds fund index call options; optional guaranteed-income riders charge extra fees.".into(),
            liquidity_lock: "7-10 year surrender schedule (usually 10%/yr penalty-free withdrawal).".into(),
            typical_cost_or_drag: "0% base fee, omits dividends, caps gains (~8.5%), resets yearly; +1%-1.5% rider.".into(),
            best_fit: "Conservative savers comparing against CDs or fixed-rate annuities over a full term.".into(),
            main_tradeoff: "Delivers bond-like compounding (~5.4%/yr historically) while locking principal for years.".into(),
            citation_ids: ids("sec_indexed_annuities_bulletin finra_indexed_annuities limra_2025_annuity_sales damodaran_histret_2026"),
        },
        ProductComparisonEntry {
            id: ProductId::Rila,
            name: "Registered Index-Linked Annuity (RILA)".into(),
            short_name: "Buffer Annuity (RILA)".into(),
            category: ProductCategoryId::IndexedAnnuityWrapper,
            risk_pooled: "First 10% of annual market loss buffered in exchange for capped rallies.".into(),
            pooling_mechanism: "Pairs a capped call with a short put, leaving deep crash risk on the buyer.".into(),
            liquidity_lock: "Typical 6-year surrender period plus Interim Value Adjustments on early exit.".into(),
            typical_cost_or_drag: "0% explicit contract fee; omits dividends, caps upside (~16%), resets yearly.".into(),
            best_fit: "Investors near retirement who want a narrow buffer and accept crash tail risk.".into(),
            main_tradeoff: "Still loses -21% on a -30% total-return drop while trailing an index by ~2.9 pts/yr.".into(),
            citation_ids: ids("sec_indexed_annuities_bulletin sec_rila_rule_2024 finra_2025_oversight_annuities limra_2025_annuity_sales damodaran_histret_2026"),
        },
        ProductComparisonEntry {
            id: ProductId::VariableAnnuity,
            name: "Variable Annuity (VA)".into(),
            short_name: "Variable Annuity".into(),
            category: ProductCategoryId::MarketAnnuityWrapper,
            risk_pooled: "Market subaccounts in a tax-deferred wrapper; optional paid income riders.".into(),
            pooling_mechanism: "Buyer bears full market risk; lifetime income requires an extra-fee guarantee rider.".into(),
            liquidity_lock: "Typical 6-8 year surrender schedule plus 10% IRS penalty on gains before 59.5.".into(),
            typical_cost_or_drag: "~2.2%-2.5%/yr base fees, ~3.0%-3.75%/yr with income rider; 3%-8% commissions.".into(),
            best_fit: "Rarely optimal; at best, fee-only low-cost contracts after maxing tax-advantaged accounts.".into(),
            main_tradeoff: "Compounding 2.5%-3.5% annual fees and ordinary-income taxes erode tax deferral.".into(),
            citation_ids: ids("sec_variable_annuities_guide egan_ge_tang_2022 finra_2025_oversight_annuities limra_2025_annuity_sales"),
        },
    ]
}
