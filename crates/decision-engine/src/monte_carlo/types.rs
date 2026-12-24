//! Wire contracts and pluggable solver/pricer traits for the Monte Carlo retirement engine.
//!
//! All runtime input/output structs use `camelCase` serialization matching
//! `personal-finance/src/services/investments/wealth-planning-types.ts` and the
//! `@apadgett/decision-engine` WASM API specification.

use serde::{Deserialize, Serialize};

use crate::types::{
    AccountBalances, AdoptedRothConversionStrategy, AdoptedStrategies, ColaMode, ReturnModelMode,
    Sex, TaxConfig, TaxRegimeMode, WithdrawalStrategyMode,
};

use super::guardrails::GuardrailsSummary;
use super::historical::{HistoricalDataSpan, HistoricalPortfolioWeights};

const fn default_true() -> bool {
    true
}

/// Recurring or one-time real cashflow event applied over `[start_age, end_age]` inclusive.
///
/// Negative `annual_amount` represents an expense/outflow (e.g., pre-Medicare healthcare);
/// positive `annual_amount` represents an inflow or spend reduction (e.g., mortgage payoff).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct PlanningLifeEvent {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
    pub start_age: i32,
    pub end_age: i32,
    pub annual_amount: f64,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

/// Complete input specification for [`super::engine::run_monte_carlo_retirement`].
///
/// Preserves all 27 legacy `personal-finance` fields plus backward-compatible optional
/// extensions (`current_year`, `tax_config`, `adopted_strategies`, explicit bucket
/// pre-retirement contributions).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct MonteCarloInput {
    pub current_invested_assets: f64,
    pub current_age: f64,
    pub target_retirement_age: f64,
    pub life_expectancy_age: f64,
    pub monthly_savings_contribution: f64,
    pub annual_retirement_spend: f64,
    pub social_security_monthly_est: f64,
    pub social_security_start_age: f64,
    pub expected_real_return_pct: f64,
    pub return_volatility_pct: f64,
    pub safe_withdrawal_rate_pct: f64,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partner_age: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partner_social_security_monthly_est: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partner_social_security_start_age: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annual_pension_or_other_income: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub taxable_invested_assets: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retirement_pre_tax_assets: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retirement_roth_assets: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_retirement_tax_rate_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub essential_annual_spend: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub life_events: Option<Vec<PlanningLifeEvent>>,
    /// Return generation engine (`parametric` default in bare engine; `block_bootstrap` for 1928–2025).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub return_model: Option<ReturnModelMode>,
    /// Macro sleeve weights used to blend historical real returns in block-bootstrap mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub portfolio_weights: Option<HistoricalPortfolioWeights>,
    /// Contiguous block length in years for circular block bootstrap (default `3`, clamped `1..=10`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_size_years: Option<u16>,
    /// Retirement withdrawal rule (`fixed_real` default or `guardrails`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub withdrawal_strategy: Option<WithdrawalStrategyMode>,
    #[serde(default)]
    pub skip_sensitivity: bool,
    /// Skip per-year percentile array construction & sorting (compute retirement/end scalars only).
    #[serde(default)]
    pub skip_series: bool,
    /// Deterministic FI waterfall / Coast-FI / after-tax progress only (0 Monte Carlo simulations).
    #[serde(default)]
    pub skip_simulation: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulations: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u32>,

    // --- Additive pure-Rust / Decision Lab extensions ---
    /// Explicit calendar year for `series[y].year = current_year + y` (defaults to `2026`, zero wall-clock I/O).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_year: Option<i32>,
    /// Optional federal/state progressive or flat tax configuration (defaults to `Flat` in bare engine).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tax_config: Option<TaxConfig>,
    /// Optional adopted strategy overlay (SPIA purchase, Social Security claiming, Roth conversion ladder).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adopted_strategies: Option<AdoptedStrategies>,
    /// Optional explicit annual pre-retirement Traditional 401(k)/IRA contribution ($/yr).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annual_pre_tax_contribution: Option<f64>,
    /// Optional explicit annual pre-retirement Roth/HSA tax-free contribution ($/yr).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annual_roth_contribution: Option<f64>,
    /// Optional explicit annual pre-retirement Taxable brokerage contribution ($/yr).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annual_taxable_contribution: Option<f64>,
    /// Optional annual gross earned household income ($/yr) for working-age marginal tax calculations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annual_income_gross: Option<f64>,
}

impl Default for MonteCarloInput {
    fn default() -> Self {
        Self {
            current_invested_assets: 400_000.0,
            current_age: 35.0,
            target_retirement_age: 60.0,
            life_expectancy_age: 90.0,
            monthly_savings_contribution: 3_000.0,
            annual_retirement_spend: 80_000.0,
            social_security_monthly_est: 2_000.0,
            social_security_start_age: 67.0,
            expected_real_return_pct: 5.5,
            return_volatility_pct: 12.0,
            safe_withdrawal_rate_pct: 4.0,
            partner_age: None,
            partner_social_security_monthly_est: None,
            partner_social_security_start_age: None,
            annual_pension_or_other_income: None,
            taxable_invested_assets: None,
            retirement_pre_tax_assets: None,
            retirement_roth_assets: None,
            effective_retirement_tax_rate_pct: None,
            essential_annual_spend: None,
            life_events: None,
            return_model: None,
            portfolio_weights: None,
            block_size_years: None,
            withdrawal_strategy: None,
            skip_sensitivity: false,
            skip_series: false,
            skip_simulation: false,
            simulations: None,
            seed: None,
            current_year: None,
            tax_config: None,
            adopted_strategies: None,
            annual_pre_tax_contribution: None,
            annual_roth_contribution: None,
            annual_taxable_contribution: None,
            annual_income_gross: None,
        }
    }
}

/// Dynamic Adjusted FI Waterfall decomposition.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct FiWaterfall {
    pub gross_fi_number: f64,
    pub guaranteed_income_offset: f64,
    pub pre_ss_bridge_reserve: f64,
    pub life_events_pv_impact: f64,
    pub adjusted_fi_number: f64,
    pub annual_guaranteed_income: f64,
    pub net_annual_withdrawal_post_ss: f64,
}

/// Compact scenario summary used in the sensitivity matrix.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct MonteCarloScenarioSnapshot {
    pub fi_number: f64,
    pub success_rate_pct: f64,
    pub fi_age_p50: Option<i32>,
    pub median_at_retirement: f64,
}

/// Sensitivity stress-test matrix around the baseline plan.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct MonteCarloSensitivity {
    pub spend_minus_15: MonteCarloScenarioSnapshot,
    pub baseline: MonteCarloScenarioSnapshot,
    pub spend_plus_15: MonteCarloScenarioSnapshot,
    pub retire_3_yrs_earlier: MonteCarloScenarioSnapshot,
    pub retire_3_yrs_later: MonteCarloScenarioSnapshot,
    pub swr_35_fi_number: f64,
    pub swr_45_fi_number: f64,
}

/// Single annual point along the Monte Carlo wealth fan curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct MonteCarloYearPoint {
    pub age: i32,
    pub year: i32,
    pub p10: f64,
    pub p25: f64,
    pub p50: f64,
    pub p75: f64,
    pub p90: f64,
}

/// Cross-path median lifetime tax, RMD, IRMAA, and Roth conversion statistics.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct MonteCarloTaxSummary {
    pub median_lifetime_federal_tax: f64,
    pub median_lifetime_state_tax: f64,
    pub median_lifetime_irmaa: f64,
    pub median_total_lifetime_tax: f64,
    pub median_effective_tax_rate_pct: f64,
    pub median_peak_marginal_rate_pct: f64,
    pub median_lifetime_rmd_total: f64,
    pub median_lifetime_roth_converted: f64,
    pub pct_paths_hit_irmaa: f64,
}

/// Projected 3-bucket balances at target retirement/purchase age across P25/P50/P75 percentiles.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct ProjectedBucketsSummary {
    pub p25: AccountBalances,
    pub p50: AccountBalances,
    pub p75: AccountBalances,
}

/// Cross-path median execution summary when an adopted SPIA purchase executes in Monte Carlo.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct MonteCarloSpiaSummary {
    pub executed_purchase_age: u16,
    pub premium_paid: f64,
    pub initial_annual_real_income: f64,
    pub funded_traditional: f64,
    pub funded_taxable: f64,
    pub funded_roth: f64,
    pub upfront_tax_paid: f64,
}

/// Full Monte Carlo retirement projection output (`camelCase` matching `personal-finance` & WASM contract).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct MonteCarloResult {
    pub gross_fi_number: f64,
    pub fi_number: f64,
    pub fi_waterfall: FiWaterfall,
    pub lean_fi_number: f64,
    pub fat_fi_number: f64,
    pub fi_progress_pct: f64,
    pub gross_fi_progress_pct: f64,
    pub after_tax_invested_assets: f64,
    pub after_tax_fi_progress_pct: f64,
    pub coast_fi_number: f64,
    pub is_coast_fi_reached: bool,
    pub projected_fi_age_p50: Option<i32>,
    pub projected_fi_year_p50: Option<i32>,
    pub projected_fi_age_p25: Option<i32>,
    pub projected_fi_age_p75: Option<i32>,
    pub years_to_fi_p50: Option<i32>,
    pub success_rate_pct: f64,
    pub median_at_retirement: f64,
    pub median_at_end: f64,
    pub p10_at_end: f64,
    pub p90_at_end: f64,
    pub series: Vec<MonteCarloYearPoint>,
    pub return_model: ReturnModelMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub historical_data_span: Option<HistoricalDataSpan>,
    pub withdrawal_strategy: WithdrawalStrategyMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guardrails: Option<GuardrailsSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sensitivity: Option<MonteCarloSensitivity>,
    pub tax_mode: TaxRegimeMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tax_summary: Option<MonteCarloTaxSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projected_buckets_at_retirement: Option<ProjectedBucketsSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spia_summary: Option<MonteCarloSpiaSummary>,
}

// ---------------------------------------------------------------------------
// Pluggable Annual Tax Solver & SPIA Payout Pricer Hooks
// ---------------------------------------------------------------------------

/// Single-path, single-year tax & drawdown request passed to an [`AnnualTaxSolver`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnnualTaxYearRequest<'a> {
    /// Primary taxpayer's age at the end of this simulation year.
    pub primary_age: u16,
    /// Optional partner's age at the end of this simulation year (`None` for single-life).
    pub partner_age: Option<u16>,
    /// Post-growth balances across Traditional, Taxable, and Roth buckets before drawdown/conversion.
    pub balances: AccountBalances,
    /// Start-of-year (prior year-end) Traditional balance governing IRS Uniform Lifetime Table RMDs.
    pub prior_year_end_traditional: f64,
    /// Desired after-tax retirement spending (or positive net pre-retirement outflow need when `!is_retired`).
    pub target_after_tax_spend: f64,
    /// Gross annual Social Security benefits received this year (primary + partner + spousal/survivor).
    pub social_security_gross: f64,
    /// Gross annual fully taxable ordinary non-portfolio income (pension + ordinary portion of SPIA).
    pub ordinary_income_gross: f64,
    /// Tax-free guaranteed income (Roth-funded SPIA + taxable-SPIA IRC §72(b) basis exclusion).
    pub tax_free_income: f64,
    /// Net life-event cashflow delta (`+` inflow / spend reduction, `-` extra outflow).
    pub life_event_delta: f64,
    /// `true` during retirement years (`age > ret_age`), `false` during accumulation years.
    pub is_retired: bool,
    /// Active Roth conversion directive for this year when enabled and `age` is inside `start_age..=end_age`.
    pub roth_conversion: Option<&'a AdoptedRothConversionStrategy>,
    /// Optional 2-year lookback MAGI governing this year's Medicare IRMAA tier (`None` uses steady-state MAGI).
    pub irmaa_lookback_magi: Option<f64>,
    /// Tax configuration (`Flat` vs `Progressive`, filing status, state tax, RMD/IRMAA flags, birth years).
    pub tax_config: &'a TaxConfig,
}

/// Single-path, single-year outcome returned by an [`AnnualTaxSolver`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AnnualTaxYearOutcome {
    /// Updated balances across Traditional, Taxable, and Roth buckets after withdrawals & conversions.
    pub balances: AccountBalances,
    /// Federal ordinary + LTCG + NIIT tax paid this year.
    pub federal_tax: f64,
    /// State income tax paid this year.
    pub state_tax: f64,
    /// Medicare IRMAA surcharge paid this year.
    pub irmaa: f64,
    /// Peak marginal federal ordinary rate reached this year (decimal, e.g. `0.22`).
    pub marginal_rate: f64,
    /// Gross reportable income for the year (denominator for lifetime effective tax rate).
    pub gross_income: f64,
    /// Modified Adjusted Gross Income recorded into the path's 2-year IRMAA lookback buffer.
    pub magi: f64,
    /// Required Minimum Distribution drawn from Traditional accounts this year.
    pub rmd_taken: f64,
    /// Gross dollars converted from Traditional to Roth this year.
    pub roth_converted: f64,
    /// Whether this path incurred any Medicare IRMAA surcharge tier this year.
    pub hit_irmaa: bool,
}

/// Pluggable annual tax, drawdown, RMD, IRMAA, and Roth conversion solver for the Monte Carlo loop.
///
/// [`super::strategies::FlatTaxSolver`] is the built-in default matching `personal-finance`'s
/// `Taxable -> Pre-Tax grossed up by 1/(1-t) -> Roth` waterfall bit-for-bit. Wave 1C plugs
/// `crate::tax::solver` into this trait for full progressive US Federal/State/SS/LTCG/NIIT/IRMAA/RMD
/// execution without changing any Monte Carlo loop internals.
pub trait AnnualTaxSolver {
    fn solve_year(&self, req: &AnnualTaxYearRequest<'_>) -> AnnualTaxYearOutcome;
}

/// Pricing request for computing the market payout rate and IRC §72(b) exclusion ratio
/// of an adopted SPIA executed inside Monte Carlo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpiaQuoteRequest {
    pub purchase_age: u16,
    pub partner_purchase_age: Option<u16>,
    pub primary_sex: Sex,
    pub partner_sex: Sex,
    pub survivor_pct: f64,
    pub cola_mode: ColaMode,
    pub period_certain_years: u16,
    pub insurer_load: f64,
}

/// Actuarial SPIA payout quote used when executing an adopted SPIA purchase in Monte Carlo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpiaQuote {
    /// Annual initial real payout per $1 of net premium paid to the insurer.
    pub market_payout_rate: f64,
    /// IRC §72(b) tax-free return-of-basis fraction for non-qualified (taxable-funded) payouts.
    pub exclusion_ratio: f64,
    /// Number of years over which non-qualified cost basis is recovered (`round(annuitant_life_exp)`).
    pub basis_recovery_years: u16,
}

/// Pluggable SPIA payout pricer trait (defaulted to [`super::strategies::DefaultSpiaPricer`]
/// backed directly by `crate::mortality` SOA 2012 IAM Basic single/joint survival curves).
pub trait SpiaPayoutPricer {
    fn quote(&self, req: &SpiaQuoteRequest) -> SpiaQuote;
}

/// Request payload for `projectPreRetirementBuckets`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct BucketProjectionInput {
    pub current_age: f64,
    pub target_age: u16,
    pub balances: AccountBalances,
    #[serde(default)]
    pub annual_pre_tax_contribution: f64,
    #[serde(default)]
    pub annual_roth_contribution: f64,
    #[serde(default)]
    pub annual_taxable_contribution: f64,
    pub expected_real_return_pct: f64,
    pub return_volatility_pct: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub return_model: Option<ReturnModelMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub portfolio_weights: Option<HistoricalPortfolioWeights>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_size_years: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulations: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u32>,
}

impl BucketProjectionInput {
    /// Convert compact bucket projection inputs into an accumulation-only `MonteCarloInput`.
    #[must_use]
    pub fn into_monte_carlo_input(self) -> (MonteCarloInput, u16) {
        let target_age = self.target_age;
        let total_annual_contrib = self.annual_pre_tax_contribution.max(0.0)
            + self.annual_roth_contribution.max(0.0)
            + self.annual_taxable_contribution.max(0.0);
        let mc = MonteCarloInput {
            current_invested_assets: self.balances.total().max(0.0),
            current_age: self.current_age,
            target_retirement_age: f64::from(target_age).max(self.current_age),
            life_expectancy_age: (f64::from(target_age) + 20.0).clamp(90.0, 105.0),
            monthly_savings_contribution: total_annual_contrib / 12.0,
            annual_retirement_spend: 0.0,
            social_security_monthly_est: 0.0,
            social_security_start_age: 67.0,
            expected_real_return_pct: self.expected_real_return_pct,
            return_volatility_pct: self.return_volatility_pct,
            safe_withdrawal_rate_pct: 4.0,
            taxable_invested_assets: Some(self.balances.taxable.max(0.0)),
            retirement_pre_tax_assets: Some(self.balances.traditional.max(0.0)),
            retirement_roth_assets: Some(self.balances.roth.max(0.0)),
            return_model: self.return_model,
            portfolio_weights: self.portfolio_weights,
            block_size_years: self.block_size_years,
            simulations: self.simulations,
            seed: self.seed,
            annual_pre_tax_contribution: Some(self.annual_pre_tax_contribution.max(0.0)),
            annual_roth_contribution: Some(self.annual_roth_contribution.max(0.0)),
            annual_taxable_contribution: Some(self.annual_taxable_contribution.max(0.0)),
            ..MonteCarloInput::default()
        };
        (mc, target_age)
    }
}

/// Output payload for `projectPreRetirementBuckets`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct BucketProjectionResult {
    pub target_age: u16,
    pub p25: AccountBalances,
    pub p50: AccountBalances,
    pub p75: AccountBalances,
}

/// Request payload for `blendHistoricalYearReturn`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct HistoricalBlendRequest {
    pub row: super::historical::HistoricalAnnualReturn,
    pub weights: HistoricalPortfolioWeights,
}
