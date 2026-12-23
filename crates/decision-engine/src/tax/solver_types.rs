//! Data structures for annual tax calculation and after-tax withdrawal solving.

use serde::{Deserialize, Serialize};

use crate::tax::brackets::BracketHeadroom;
use crate::types::AccountBalances;

/// Inputs for a single tax-year federal, state, NIIT, Social Security, and IRMAA calculation.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase", default)]
pub struct AnnualTaxInput {
    /// Non-Social-Security ordinary income (Traditional withdrawals, Roth conversions,
    /// pensions, taxable SPIA payouts, wages, ordinary interest).
    pub ordinary_income: f64,
    /// Realized long-term capital gains and qualified dividends.
    #[serde(alias = "longTermCapitalGains")]
    pub ltcg_income: f64,
    /// Gross annual Social Security benefits received.
    #[serde(alias = "socialSecurityGross")]
    pub ss_gross: f64,
    /// Additional non-LTCG net investment income already included in `ordinary_income`
    /// (e.g. taxable bond interest / non-qualified dividends) subject to 3.8% NIIT.
    pub other_net_investment_income: f64,
    /// Primary taxpayer age during the tax year.
    pub primary_age: u16,
    /// Partner age during the tax year (`None` for single filers).
    pub partner_age: Option<u16>,
    /// Optional 2-year lookback MAGI governing Medicare IRMAA surcharges.
    /// When `None`, steady-state current-year MAGI is used for single-year queries.
    #[serde(alias = "priorMagiForIrmaa")]
    pub irmaa_lookback_magi: Option<f64>,
    /// Portion of `ordinary_income` coming from qualified retirement distributions
    /// (401k/IRA/pension/taxable SPIA). When `None`, retirement evaluations treat all
    /// `ordinary_income` as retirement distributions; working-age wage evaluations pass `Some(0.0)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retirement_ordinary_income: Option<f64>,
}

/// Zero-allocation annual tax summary used inside Monte Carlo and root-finding loops.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct AnnualTaxCore {
    pub gross_income: f64,
    pub magi: f64,
    pub standard_deduction: f64,
    pub taxable_ss: f64,
    pub taxable_ss_fraction: f64,
    pub ss_torpedo_inclusion: f64,
    pub taxable_ordinary_income: f64,
    pub taxable_ltcg_income: f64,
    pub total_taxable_income: f64,
    pub federal_ordinary_tax: f64,
    pub federal_ltcg_tax: f64,
    pub niit_tax: f64,
    pub federal_total_tax: f64,
    pub state_taxable_income: f64,
    pub state_tax: f64,
    pub irmaa_surcharge: f64,
    pub irmaa_tier: u8,
    pub total_tax: f64,
    /// Statutory marginal federal ordinary rate hit (after any tax-hike shift/multiplier).
    pub marginal_ordinary_rate: f64,
    /// Effective next-dollar marginal rate on ordinary income (including SS torpedo + state tax).
    pub effective_marginal_rate: f64,
    /// Effective total tax rate (`total_tax / gross_income`).
    pub effective_tax_rate: f64,
}

/// Complete annual tax breakdown including per-bracket and IRMAA cliff headroom.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct AnnualTaxBreakdown {
    pub gross_income: f64,
    pub magi: f64,
    pub standard_deduction: f64,
    pub taxable_ss: f64,
    pub taxable_ss_fraction: f64,
    pub ss_torpedo_inclusion: f64,
    pub taxable_ordinary_income: f64,
    pub taxable_ltcg_income: f64,
    pub total_taxable_income: f64,
    pub federal_ordinary_tax: f64,
    pub federal_ltcg_tax: f64,
    pub niit_tax: f64,
    pub federal_total_tax: f64,
    pub state_taxable_income: f64,
    pub state_tax: f64,
    pub irmaa_surcharge: f64,
    pub irmaa_tier: u8,
    pub total_tax: f64,
    pub marginal_ordinary_rate: f64,
    pub effective_marginal_rate: f64,
    pub effective_tax_rate: f64,
    /// Ordinary taxable income remaining before entering the next higher federal bracket (`0.0` at 37%).
    pub headroom_to_next_bracket: f64,
    /// Remaining MAGI before crossing the next Medicare IRMAA surcharge cliff (`None` at tier 5).
    pub headroom_to_next_irmaa_cliff: Option<f64>,
    /// Remaining ordinary taxable income headroom to the top of each finite federal bracket.
    pub bracket_headroom: Vec<BracketHeadroom>,
}

/// Struct-based request for the after-tax withdrawal solver (supports 2-year IRMAA lookback
/// and non-cash ordinary income such as simultaneous Roth conversions).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WithdrawalSolveRequest {
    pub target_net_spend: f64,
    pub buckets: AccountBalances,
    pub embedded_gain_share: f64,
    /// Cash-providing fixed ordinary income (pensions, taxable SPIA payouts, wages).
    pub fixed_ordinary_income: f64,
    /// Non-cash ordinary taxable income (e.g. Roth conversion in the same tax year).
    pub non_cash_ordinary_income: f64,
    pub ss_gross: f64,
    pub rmd_min: f64,
    pub age: u16,
    pub partner_age: Option<u16>,
    /// Optional 2-year lookback MAGI (`None` uses steady-state current-year MAGI).
    pub irmaa_lookback_magi: Option<f64>,
}

/// Output of `solve_after_tax_withdrawal` and `solve_after_tax_withdrawal_request`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct AnnualWithdrawalResult {
    pub rmd_taken: f64,
    pub withdrawn_traditional: f64,
    pub withdrawn_taxable: f64,
    pub withdrawn_roth: f64,
    pub total_gross_withdrawal: f64,
    pub realized_ltcg: f64,
    /// After-tax cash actually delivered toward `target_net_spend`.
    pub net_cash_delivered: f64,
    /// Excess after-tax cash above `target_net_spend` (e.g. from large RMDs or pension),
    /// reinvested into `ending_buckets.taxable`.
    pub surplus_cash: f64,
    /// Unmet spending shortfall if all three buckets were exhausted.
    pub shortfall: f64,
    /// Post-withdrawal balances (with any `surplus_cash` credited to `taxable`).
    pub ending_buckets: AccountBalances,
    /// Exact zero-allocation tax summary for the converged withdrawal mix.
    pub tax: AnnualTaxCore,
}
