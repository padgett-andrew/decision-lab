//! Embedded 1928–2025 historical real return series & CPI circular block bootstrap sampler.
//!
//! Sources (ported verbatim from `personal-finance/src/services/investments/historical-returns.ts`):
//! - US Equities (S&P 500 total return), US 10-Year Treasury Bonds, US 3-Month T-Bills:
//!   Aswath Damodaran (NYU Stern) Annual Returns on Stock, T.Bonds and T.Bills (1928–2025)
//!   deflated by US CPI-U (Robert Shiller / BLS annual CPI series).
//! - Developed International Equities: MSCI EAFE real total return (1970–2025) and
//!   Dimson-Marsh-Staunton / developed ex-US real equity proxy (1928–1969).

use serde::{Deserialize, Serialize};

/// First calendar year in the bundled historical real return table.
pub const HISTORICAL_START_YEAR: u16 = 1928;
/// Last calendar year in the bundled historical real return table.
pub const HISTORICAL_END_YEAR: u16 = 2025;
/// Total number of annual rows in the bundled historical table (`1928..=2025`).
pub const HISTORICAL_YEARS: usize = 98;
/// Default contiguous block length in years for circular block bootstrap sampling.
pub const DEFAULT_BLOCK_SIZE_YEARS: u16 = 3;
/// Real implied financing spread above T-bills per 1.0x leverage above 100% NAV.
pub const LEVERAGE_SPREAD_REAL: f64 = 0.0075;

/// Single calendar year's real (inflation-adjusted) asset-class total returns and annual CPI.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct HistoricalAnnualReturn {
    pub year: u16,
    pub us_equity: f64,
    pub intl_equity: f64,
    pub bond: f64,
    pub cash: f64,
    pub cpi: f64,
}

/// Macro sleeve weights used to blend historical real returns (including optional return-stacked leverage).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct HistoricalPortfolioWeights {
    pub equity_weight: f64,
    pub bond_weight: f64,
    pub cash_weight: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub managed_futures_weight: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unclassified_weight: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intl_equity_share: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leverage_ratio: Option<f64>,
}

/// Metadata describing the historical return span and block length used in block-bootstrap mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct HistoricalDataSpan {
    pub start_year: u16,
    pub end_year: u16,
    pub years: u16,
    pub block_size_years: u16,
}

/// Summary statistics over an annual real return series (all values in percent, 2 decimals).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct HistoricalStatsSummary {
    pub arithmetic_mean_pct: f64,
    pub geometric_mean_pct: f64,
    pub volatility_pct: f64,
    pub worst_year_pct: f64,
    pub best_year_pct: f64,
    pub worst_three_year_cumulative_pct: f64,
}

const fn row(
    year: u16,
    us_equity: f64,
    intl_equity: f64,
    bond: f64,
    cash: f64,
    cpi: f64,
) -> HistoricalAnnualReturn {
    HistoricalAnnualReturn {
        year,
        us_equity,
        intl_equity,
        bond,
        cash,
        cpi,
    }
}

/// Exact 98-year bundled real total return & CPI table (`1928..=2025`).
#[rustfmt::skip]
pub const HISTORICAL_ANNUAL_REAL_RETURNS: [HistoricalAnnualReturn; HISTORICAL_YEARS] = [
    row(1928,  0.455,  0.242,  0.020,  0.043, -0.012),
    row(1929, -0.088, -0.105,  0.036,  0.026,  0.006),
    row(1930, -0.200, -0.184,  0.116,  0.116, -0.064),
    row(1931, -0.381, -0.268,  0.074,  0.128, -0.093),
    row(1932,  0.018,  0.115,  0.213,  0.127, -0.103),
    row(1933,  0.488,  0.342,  0.011,  0.002,  0.008),
    row(1934, -0.026,  0.092,  0.064, -0.012,  0.015),
    row(1935,  0.425,  0.196,  0.014, -0.027,  0.030),
    row(1936,  0.300,  0.228,  0.036, -0.012,  0.014),
    row(1937, -0.371, -0.165, -0.015, -0.025,  0.029),
    row(1938,  0.330, -0.022,  0.072,  0.029, -0.028),
    row(1939, -0.011, -0.098,  0.044,  0.001,  0.000),
    row(1940, -0.114, -0.152,  0.046, -0.007,  0.007),
    row(1941, -0.206,  0.024, -0.110, -0.089,  0.099),
    row(1942,  0.092,  0.085, -0.056, -0.080,  0.090),
    row(1943,  0.214,  0.162, -0.005, -0.026,  0.030),
    row(1944,  0.166,  0.112,  0.002, -0.019,  0.023),
    row(1945,  0.328,  0.145,  0.015, -0.018,  0.022),
    row(1946, -0.224, -0.064, -0.127, -0.150,  0.181),
    row(1947, -0.033, -0.072, -0.073, -0.076,  0.088),
    row(1948,  0.026, -0.035, -0.010, -0.021,  0.030),
    row(1949,  0.207,  0.058,  0.069,  0.032, -0.021),
    row(1950,  0.234,  0.072, -0.060, -0.044,  0.059),
    row(1951,  0.166,  0.068, -0.060, -0.042,  0.060),
    row(1952,  0.172,  0.054,  0.015,  0.009,  0.008),
    row(1953, -0.019,  0.145,  0.034,  0.012,  0.007),
    row(1954,  0.534,  0.365,  0.040,  0.016, -0.007),
    row(1955,  0.321,  0.152, -0.017,  0.012,  0.004),
    row(1956,  0.044,  0.018, -0.051, -0.005,  0.030),
    row(1957, -0.130, -0.062,  0.038,  0.002,  0.029),
    row(1958,  0.413,  0.295, -0.038,  0.000,  0.018),
    row(1959,  0.102,  0.242, -0.043,  0.012,  0.017),
    row(1960, -0.010,  0.098,  0.101,  0.014,  0.014),
    row(1961,  0.258,  0.142,  0.015,  0.014,  0.007),
    row(1962, -0.099, -0.058,  0.044,  0.015,  0.013),
    row(1963,  0.207,  0.088,  0.002,  0.014,  0.016),
    row(1964,  0.151,  0.045,  0.025,  0.024,  0.010),
    row(1965,  0.103,  0.072, -0.012,  0.020,  0.019),
    row(1966, -0.130, -0.096, -0.006,  0.012,  0.035),
    row(1967,  0.202,  0.158, -0.045,  0.012,  0.030),
    row(1968,  0.058,  0.184, -0.014,  0.005,  0.047),
    row(1969, -0.137,  0.028, -0.106,  0.004,  0.062),
    row(1970, -0.019, -0.156,  0.106,  0.008,  0.056),
    row(1971,  0.105,  0.258,  0.063,  0.011,  0.033),
    row(1972,  0.148,  0.324, -0.006,  0.007,  0.034),
    row(1973, -0.212, -0.215, -0.046, -0.016,  0.087),
    row(1974, -0.340, -0.316, -0.092, -0.039,  0.123),
    row(1975,  0.281,  0.264, -0.031, -0.011,  0.069),
    row(1976,  0.180, -0.022,  0.105,  0.002,  0.049),
    row(1977, -0.130,  0.106, -0.050, -0.015,  0.067),
    row(1978, -0.023,  0.216, -0.093, -0.017,  0.090),
    row(1979,  0.046, -0.075, -0.111, -0.028,  0.133),
    row(1980,  0.171,  0.090, -0.138, -0.010,  0.125),
    row(1981, -0.125, -0.103, -0.006,  0.047,  0.089),
    row(1982,  0.160, -0.055,  0.279,  0.065,  0.038),
    row(1983,  0.178,  0.192, -0.006,  0.047,  0.038),
    row(1984,  0.021,  0.033,  0.094,  0.056,  0.039),
    row(1985,  0.264,  0.504,  0.211,  0.036,  0.038),
    row(1986,  0.172,  0.675,  0.230,  0.048,  0.011),
    row(1987,  0.013,  0.194, -0.089,  0.014,  0.044),
    row(1988,  0.119,  0.228,  0.036,  0.022,  0.044),
    row(1989,  0.256,  0.056,  0.124,  0.036,  0.046),
    row(1990, -0.086, -0.278,  0.001,  0.015,  0.061),
    row(1991,  0.264,  0.088,  0.117,  0.024,  0.031),
    row(1992,  0.045, -0.146,  0.063,  0.006,  0.029),
    row(1993,  0.070,  0.290,  0.112,  0.003,  0.027),
    row(1994, -0.013,  0.050, -0.104,  0.012,  0.027),
    row(1995,  0.338,  0.085,  0.205,  0.029,  0.025),
    row(1996,  0.188,  0.027, -0.018,  0.017,  0.033),
    row(1997,  0.309,  0.001,  0.081,  0.033,  0.017),
    row(1998,  0.263,  0.181,  0.131,  0.032,  0.016),
    row(1999,  0.177,  0.237, -0.106,  0.019,  0.027),
    row(2000, -0.120, -0.170,  0.129,  0.023,  0.034),
    row(2001, -0.133, -0.227,  0.039,  0.018,  0.016),
    row(2002, -0.238, -0.179,  0.124, -0.008,  0.024),
    row(2003,  0.260,  0.360, -0.015, -0.009,  0.019),
    row(2004,  0.072,  0.164,  0.011, -0.020,  0.033),
    row(2005,  0.013,  0.098, -0.005, -0.004,  0.034),
    row(2006,  0.128,  0.232, -0.005,  0.022,  0.025),
    row(2007,  0.014,  0.068,  0.059,  0.006,  0.041),
    row(2008, -0.367, -0.434,  0.200,  0.013,  0.001),
    row(2009,  0.226,  0.283, -0.135, -0.025,  0.027),
    row(2010,  0.132,  0.062,  0.069, -0.014,  0.015),
    row(2011, -0.008, -0.147,  0.127, -0.029,  0.030),
    row(2012,  0.139,  0.153,  0.012, -0.017,  0.017),
    row(2013,  0.302,  0.209, -0.104, -0.014,  0.015),
    row(2014,  0.126, -0.056,  0.099, -0.007,  0.008),
    row(2015,  0.006, -0.015,  0.005, -0.007,  0.007),
    row(2016,  0.095, -0.011, -0.014, -0.017,  0.021),
    row(2017,  0.191,  0.225,  0.007, -0.012,  0.021),
    row(2018, -0.060, -0.154, -0.019,  0.000,  0.019),
    row(2019,  0.283,  0.193,  0.072, -0.002,  0.023),
    row(2020,  0.165,  0.063,  0.098, -0.010,  0.014),
    row(2021,  0.201,  0.040, -0.107, -0.065,  0.070),
    row(2022, -0.230, -0.197, -0.228, -0.042,  0.065),
    row(2023,  0.220,  0.143,  0.005,  0.016,  0.034),
    row(2024,  0.214,  0.009, -0.044,  0.022,  0.029),
    row(2025,  0.143,  0.168,  0.026,  0.015,  0.027),
];

pub(crate) fn round_fixed(value: f64, decimals: i32) -> f64 {
    if !value.is_finite() {
        return value;
    }
    let scale = 10_f64.powi(decimals);
    let rounded = (value * scale).round() / scale;
    if rounded == 0.0 {
        0.0
    } else {
        rounded
    }
}

/// Computes a single historical year's blended real portfolio return from macro
/// sleeve weights, including optional return-stacked leverage financing drag.
#[must_use]
pub fn blend_historical_year_return(
    row: &HistoricalAnnualReturn,
    weights: &HistoricalPortfolioWeights,
) -> f64 {
    let intl_share = weights.intl_equity_share.unwrap_or(0.3).clamp(0.0, 1.0);
    let global_equity = (1.0 - intl_share) * row.us_equity + intl_share * row.intl_equity;

    // Unclassified assets default to a conservative 60/40 equity/bond proxy.
    let unclass = weights.unclassified_weight.unwrap_or(0.0).max(0.0);
    let w_eq = weights.equity_weight.max(0.0) + unclass * 0.6;
    let w_bond = weights.bond_weight.max(0.0) + unclass * 0.4;
    let w_cash = weights.cash_weight.max(0.0);
    let w_mf = weights.managed_futures_weight.unwrap_or(0.0).max(0.0);

    // Trend-following managed futures sleeve: T-bill real rate + modest carry + crisis convexity.
    let mf_return = if w_mf > 0.0 {
        row.cash
            + 0.022
            + 0.18 * (-global_equity - 0.08).max(0.0)
            + 0.12 * (-row.bond - 0.08).max(0.0)
    } else {
        0.0
    };

    let gross_return =
        w_eq * global_equity + w_bond * row.bond + w_cash * row.cash + w_mf * mf_return;

    let total_exposure = w_eq + w_bond + w_cash + w_mf;
    let leverage = match weights.leverage_ratio {
        Some(l) if l.is_finite() && l > 0.0 => l,
        _ => total_exposure,
    };
    let borrowed_exposure = (leverage - 1.0).max(0.0);
    let financing_drag = borrowed_exposure * (row.cash + LEVERAGE_SPREAD_REAL);

    (gross_return - financing_drag).max(-0.95)
}

/// Returns the canonical 98-year (1928–2025) annual real return & CPI series.
#[must_use]
pub fn get_historical_annual_returns() -> &'static [HistoricalAnnualReturn] {
    &HISTORICAL_ANNUAL_REAL_RETURNS
}

/// Precomputes the 98-year annual blended real return vector for a portfolio.
#[must_use]
pub fn compute_portfolio_historical_returns(weights: &HistoricalPortfolioWeights) -> Vec<f64> {
    HISTORICAL_ANNUAL_REAL_RETURNS
        .iter()
        .map(|r| blend_historical_year_return(r, weights))
        .collect()
}

/// Infers a clean unlevered equity/bond/cash weight blend when no X-Ray
/// allocation is available, anchoring to the requested real return target.
#[must_use]
pub fn infer_historical_weights_from_return(
    expected_real_return_pct: f64,
) -> HistoricalPortfolioWeights {
    let clamped = expected_real_return_pct.clamp(0.5, 8.5);
    if clamped <= 2.0 {
        let bond_weight = ((clamped - 0.5) / 1.5).clamp(0.0, 1.0);
        return HistoricalPortfolioWeights {
            equity_weight: 0.0,
            bond_weight: round_fixed(bond_weight, 3),
            cash_weight: round_fixed(1.0 - bond_weight, 3),
            managed_futures_weight: None,
            unclassified_weight: None,
            intl_equity_share: Some(0.3),
            leverage_ratio: Some(1.0),
        };
    }
    let equity_weight = ((clamped - 2.0) / 4.5).clamp(0.0, 1.0);
    HistoricalPortfolioWeights {
        equity_weight: round_fixed(equity_weight, 3),
        bond_weight: round_fixed(1.0 - equity_weight, 3),
        cash_weight: 0.0,
        managed_futures_weight: None,
        unclassified_weight: None,
        intl_equity_share: Some(0.3),
        leverage_ratio: Some(1.0),
    }
}

/// Computes arithmetic/geometric mean, sample volatility, best/worst year, and
/// worst circular 3-year cumulative return in percent (rounded to 2 decimals).
#[must_use]
pub fn compute_historical_stats(returns: &[f64]) -> HistoricalStatsSummary {
    let n = returns.len();
    if n == 0 {
        return HistoricalStatsSummary {
            arithmetic_mean_pct: 0.0,
            geometric_mean_pct: 0.0,
            volatility_pct: 0.0,
            worst_year_pct: 0.0,
            best_year_pct: 0.0,
            worst_three_year_cumulative_pct: 0.0,
        };
    }

    let mut sum = 0.0;
    let mut log_sum = 0.0;
    let mut min_r = f64::INFINITY;
    let mut max_r = f64::NEG_INFINITY;
    for &r in returns {
        sum += r;
        log_sum += (1.0 + r).max(0.01).ln();
        if r < min_r {
            min_r = r;
        }
        if r > max_r {
            max_r = r;
        }
    }
    let n_f = n as f64;
    let mean = sum / n_f;
    let mut sq_diff = 0.0;
    for &r in returns {
        let d = r - mean;
        sq_diff += d * d;
    }
    let vol = (sq_diff / (n.saturating_sub(1).max(1) as f64)).sqrt();
    let geo = (log_sum / n_f).exp() - 1.0;

    let mut worst_3yr = f64::INFINITY;
    for i in 0..n {
        let cum =
            (1.0 + returns[i]) * (1.0 + returns[(i + 1) % n]) * (1.0 + returns[(i + 2) % n]) - 1.0;
        if cum < worst_3yr {
            worst_3yr = cum;
        }
    }

    HistoricalStatsSummary {
        arithmetic_mean_pct: round_fixed(mean * 100.0, 2),
        geometric_mean_pct: round_fixed(geo * 100.0, 2),
        volatility_pct: round_fixed(vol * 100.0, 2),
        worst_year_pct: round_fixed(min_r * 100.0, 2),
        best_year_pct: round_fixed(max_r * 100.0, 2),
        worst_three_year_cumulative_pct: round_fixed(worst_3yr * 100.0, 2),
    }
}

/// Stateful circular multi-year block bootstrap sampler over the 1928–2025 series.
///
/// Stepping year-by-year preserves contiguous `block_size`-year historical market
/// regimes (crash clusters, stagflation, stock-bond correlation shifts) and
/// maintains Common Random Numbers (CRN) alignment across scenarios.
#[derive(Debug, Clone)]
pub struct CircularBlockBootstrapState {
    pub block_size: usize,
    pub returns: Vec<f64>,
    pub cpis: Vec<f64>,
    pub indices: Vec<usize>,
    pub step_count: usize,
}

impl CircularBlockBootstrapState {
    /// Initializes a circular block bootstrap state across `sims` paths.
    #[must_use]
    pub fn new(sims: usize, weights: &HistoricalPortfolioWeights, block_size_years: u16) -> Self {
        let block_size = usize::from(block_size_years.clamp(1, 10));
        let returns = compute_portfolio_historical_returns(weights);
        let cpis = HISTORICAL_ANNUAL_REAL_RETURNS
            .iter()
            .map(|r| r.cpi)
            .collect();
        Self {
            block_size,
            returns,
            cpis,
            indices: vec![0; sims],
            step_count: 0,
        }
    }

    /// Advances all `sims` paths by one year in circular contiguous blocks and
    /// writes each path's real return & annual CPI into caller-provided buffers.
    pub fn sample_year<F>(&mut self, rng: &mut F, out_returns: &mut [f64], out_cpis: &mut [f64])
    where
        F: FnMut() -> f64,
    {
        let n = self.returns.len();
        let sims = self.indices.len();
        let start_new_block = self.step_count.is_multiple_of(self.block_size);

        for s in 0..sims {
            let idx = if start_new_block {
                ((rng() * n as f64).floor() as usize) % n
            } else {
                (self.indices[s] + 1) % n
            };
            self.indices[s] = idx;
            out_returns[s] = self.returns[idx];
            out_cpis[s] = self.cpis[idx];
        }
        self.step_count += 1;
    }
}

/// Free-function constructor matching TypeScript `createCircularBlockBootstrapState`.
#[must_use]
pub fn create_circular_block_bootstrap_state(
    sims: usize,
    weights: &HistoricalPortfolioWeights,
    block_size_years: u16,
) -> CircularBlockBootstrapState {
    CircularBlockBootstrapState::new(sims, weights, block_size_years)
}

/// Free-function step matching TypeScript `sampleCircularBlockYear`.
pub fn sample_circular_block_year<F>(
    state: &mut CircularBlockBootstrapState,
    rng: &mut F,
    out_returns: &mut [f64],
    out_cpis: &mut [f64],
) where
    F: FnMut() -> f64,
{
    state.sample_year(rng, out_returns, out_cpis);
}
