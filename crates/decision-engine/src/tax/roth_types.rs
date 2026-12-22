//! Input and output wire types for the Roth Conversion & Bracket-Filling Lab.

use serde::{Deserialize, Serialize};

use crate::types::{AccountBalances, TaxConfig};

pub(crate) const DEFAULT_PLANNING_AGE: u16 = 95;
pub(crate) const DEFAULT_REAL_RETURN: f64 = 0.05;
pub(crate) const DEFAULT_SS_START_AGE: u16 = 67;

const fn default_planning_age() -> u16 {
    DEFAULT_PLANNING_AGE
}
const fn default_real_return() -> f64 {
    DEFAULT_REAL_RETURN
}
const fn default_ss_start_age() -> u16 {
    DEFAULT_SS_START_AGE
}
const fn default_true() -> bool {
    true
}

/// Complete inputs for `evaluate_roth_conversion_lab`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct RothConversionLabInput {
    /// Starting age of the simulation (e.g. current age or retirement age).
    pub current_age: u16,
    /// Optional partner age at simulation start (`None` for single filers).
    #[serde(default)]
    pub partner_age: Option<u16>,
    /// Age at which retirement spending withdrawals begin.
    pub retirement_age: u16,
    /// Terminal age simulated (defaults to `95`).
    #[serde(default = "default_planning_age")]
    pub planning_age: u16,
    /// Starting portfolio balances across Traditional, Taxable, and Roth accounts.
    pub balances: AccountBalances,
    /// Target annual after-tax retirement spending in real (2026) dollars.
    #[serde(alias = "annualSpending")]
    pub annual_retirement_spend: f64,
    /// Expected annual real return across invested buckets (decimal, default `0.05`).
    #[serde(default = "default_real_return")]
    pub expected_real_return: f64,
    /// Optional percentage-unit alias (e.g. `5.0` for 5%) overriding `expected_real_return` when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_real_return_pct: Option<f64>,
    /// Ordinary earned income in years before `retirement_age`.
    #[serde(default)]
    pub pre_retirement_income: f64,
    /// Annual pension or other fixed ordinary income starting at `retirement_age`.
    #[serde(default)]
    pub annual_pension_income: f64,
    /// Primary gross annual Social Security benefit (real dollars, already claim-age adjusted).
    #[serde(default, alias = "primarySsAnnualReal")]
    pub primary_ss_annual: f64,
    /// Primary Social Security claiming age (default `67`).
    #[serde(default = "default_ss_start_age")]
    pub primary_ss_start_age: u16,
    /// Partner gross annual Social Security benefit (real dollars, already claim-age adjusted).
    #[serde(default, alias = "partnerSsAnnualReal")]
    pub partner_ss_annual: f64,
    /// Partner Social Security claiming age (default `67`).
    #[serde(default = "default_ss_start_age")]
    pub partner_ss_start_age: u16,
    /// Adopted SPIA real annual ordinary-taxable income stream.
    #[serde(default, alias = "annualPensionOrSpia")]
    pub spia_annual_taxable_income: f64,
    /// Adopted SPIA real annual tax-free income stream (Roth SPIA or §72(b) excluded basis).
    #[serde(default)]
    pub spia_annual_tax_free_income: f64,
    /// Age when adopted SPIA income begins (defaults to `retirement_age`).
    #[serde(default, alias = "pensionOrSpiaStartAge")]
    pub spia_start_age: Option<u16>,
    /// Target federal statutory bracket ceiling percentage to fill (`0`, `12`, `22`, `24`, `32`).
    pub target_bracket_rate_pct: f64,
    /// First primary age for executing Roth conversions (inclusive).
    pub start_age: u16,
    /// Last primary age for executing Roth conversions (inclusive).
    pub end_age: u16,
    /// Pay incremental conversion tax from Taxable brokerage first (`true`) vs. withhold from IRA (`false`).
    #[serde(default = "default_true")]
    pub pay_tax_from_taxable: bool,
    /// Cap conversions below the next Medicare IRMAA MAGI cliff in 2-year lookback years.
    #[serde(default = "default_true")]
    pub avoid_irmaa_cliff: bool,
    /// Household federal & state tax configuration.
    #[serde(default)]
    pub tax_config: TaxConfig,
    /// Optional primary age when `tax_config.future_tax_rate_shift` / `tax_hike_multiplier` starts.
    /// When `None`, tax stress parameters apply across all simulated years.
    #[serde(default)]
    pub future_tax_hike_start_age: Option<u16>,
    /// Real annual discount rate for lifetime tax PV (default `0.0` = undiscounted real dollars).
    #[serde(default)]
    pub real_discount_rate: f64,
    /// Prior 2-year MAGI used to seed the IRMAA lookback buffer before `current_age`.
    #[serde(default)]
    pub initial_lookback_magi: f64,
    /// Optional primary age when a couple transitions to Single filing (widow's tax compression).
    #[serde(default)]
    pub survivor_single_filer_age: Option<u16>,
}

/// One simulated year in the Roth conversion schedule.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct RothConversionYearRow {
    pub age: u16,
    /// Non-conversion AGI (ordinary income + taxable SS + realized LTCG).
    /// Stacked with `roth_conversion`, total height equals year MAGI.
    pub other_taxable_income: f64,
    /// Gross Traditional IRA dollars converted to Roth (added to ordinary income).
    pub roth_conversion: f64,
    /// Net dollars deposited into Roth (equals `roth_conversion` when tax is paid from Taxable).
    pub net_to_roth: f64,
    /// Incremental tax bill caused by the Roth conversion in this year.
    pub conversion_tax: f64,
    /// Mandatory Traditional IRA RMD taken this year.
    pub rmd_amount: f64,
    /// Total federal + state + NIIT + IRMAA tax paid this year.
    pub total_tax: f64,
    /// Peak federal ordinary marginal rate hit this year (decimal, e.g. `0.22`).
    pub marginal_rate: f64,
    /// Annual Medicare Part B + D IRMAA surcharge paid this year (2-year lookback).
    pub irmaa_surcharge: f64,
    /// Gross ordinary income ceiling for the target bracket (`std_deduction + bracket_cap`).
    pub bracket_cap_income: f64,
    /// Relevant Medicare IRMAA MAGI cliff threshold for this filing status.
    pub irmaa_threshold: f64,
    pub ending_traditional: f64,
    pub ending_taxable: f64,
    pub ending_roth: f64,
}

/// One candidate point in the `0% / 12% / 22% / 24% / 32%` bracket sweep.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct RothBracketSweepEntry {
    pub target_bracket_rate_pct: f64,
    pub total_converted: f64,
    pub lifetime_tax: f64,
    pub lifetime_tax_saved: f64,
    pub rmd_reduction_pct_at_start: f64,
    pub peak_marginal_rate: f64,
    pub after_tax_wealth_at_90: f64,
    pub after_tax_wealth_delta: f64,
    pub irmaa_years: u16,
    pub irmaa_years_avoided: i32,
}

/// Full output of the Roth Conversion & Bracket-Filling Lab.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct RothConversionLabResult {
    pub rmd_start_age: u16,
    pub total_converted: f64,
    pub avg_annual_conversion_room: f64,
    pub lifetime_tax_baseline: f64,
    pub lifetime_tax_converted: f64,
    pub lifetime_tax_saved: f64,
    pub rmd_at_start_baseline: f64,
    pub rmd_at_start_converted: f64,
    pub rmd_reduction_pct_at_start: f64,
    pub peak_marginal_rate_baseline: f64,
    pub peak_marginal_rate_converted: f64,
    pub after_tax_wealth_at_90_baseline: f64,
    pub after_tax_wealth_at_90_converted: f64,
    pub irmaa_years_baseline: u16,
    pub irmaa_years_converted: u16,
    pub irmaa_years_avoided: i32,
    pub recommended_bracket_rate_pct: f64,
    pub schedule: Vec<RothConversionYearRow>,
    pub baseline_schedule: Vec<RothConversionYearRow>,
    pub bracket_sweep: Vec<RothBracketSweepEntry>,
}
