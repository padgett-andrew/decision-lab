//! Input/output contracts and validation for the Social Security Claiming & Bridge Lab.

use serde::{Deserialize, Serialize};

use super::{check_claim_age, check_f64_bound};
use crate::error::EngineError;
use crate::mortality::{MAX_HEALTH_MULT, MIN_HEALTH_MULT};
use crate::types::{FilingStatus, Sex, TaxConfig};

/// Pre-Social-Security bridge funding vehicle for years between retirement and claiming.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum BridgeFundingMode {
    #[default]
    Portfolio,
    TreasuryLadder,
}

fn default_health_multiplier() -> f64 {
    1.0
}
fn default_target_retirement_age() -> u16 {
    65
}
fn default_real_rate() -> f64 {
    0.02
}
fn default_portfolio_real_return() -> f64 {
    0.05
}
fn default_marginal_tax_rate() -> f64 {
    0.22
}
fn default_other_taxable_income() -> f64 {
    40_000.0
}

/// Partner configuration for couples Social Security claiming & survivor modeling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct PartnerSsInput {
    pub current_age: u16,
    pub claim_age: u16,
    pub pia_monthly: f64,
    #[serde(default)]
    pub sex: Sex,
    #[serde(default = "default_health_multiplier")]
    pub health_multiplier: f64,
}

/// Interactive input contract for the Social Security Claiming & Bridge Lab (Single or Couples).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct SocialSecurityLabInput {
    #[serde(alias = "primaryAge")]
    pub current_age: u16,
    #[serde(default = "default_target_retirement_age")]
    pub target_retirement_age: u16,
    pub primary_claim_age: u16,
    pub primary_pia_monthly: f64,
    #[serde(default)]
    pub primary_sex: Sex,
    #[serde(default = "default_health_multiplier")]
    pub primary_health_multiplier: f64,
    #[serde(default)]
    pub partner: Option<PartnerSsInput>,
    #[serde(default = "default_real_rate")]
    pub real_rate: f64,
    #[serde(default = "default_portfolio_real_return")]
    pub portfolio_real_return: f64,
    #[serde(default)]
    pub bridge_funding_mode: BridgeFundingMode,
    #[serde(default = "default_marginal_tax_rate")]
    pub marginal_tax_rate: f64,
    #[serde(default)]
    pub state_tax_rate: f64,
    #[serde(default)]
    pub state_taxes_social_security: bool,
    #[serde(default)]
    pub filing_status: Option<FilingStatus>,
    #[serde(default = "default_other_taxable_income")]
    pub other_taxable_income: f64,
    /// Trust-fund depletion cut stress test as a decimal in `[0.0, 0.50]` (e.g. `0.0`, `0.15`, `0.23`).
    #[serde(default, alias = "benefitCutPct")]
    pub benefit_cut_rate: f64,
    /// Optional primary age when the benefit cut begins (`None` = uniform cut across all years).
    #[serde(default)]
    pub benefit_cut_start_age: Option<u16>,
    /// Optional full progressive federal + 2026 state tax configuration.
    /// When `Some` with `TaxRegimeMode::Progressive`, after-tax SS benefits are evaluated via
    /// `compute_annual_tax_core` instead of flat `marginal_tax_rate` / `state_tax_rate`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tax_config: Option<TaxConfig>,
}

/// One point on the cumulative real after-tax Social Security benefit curve (`ages 62..=95`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct CumulativeSsPoint {
    pub age: u16,
    pub claim_62: f64,
    pub claim_67: f64,
    pub selected: f64,
}

/// One cell in the claiming-age PV grid (9 ages for single; 4x4 key-age matrix for couples).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct SsAgeGridEntry {
    pub primary_claim_age: u16,
    pub partner_claim_age: Option<u16>,
    pub combined_monthly_benefit: f64,
    pub survivor_monthly_benefit: f64,
    pub expected_pv: f64,
    pub pv_gain_vs_62: f64,
    pub is_optimal: bool,
}

/// Complete output of the Social Security Claiming & Bridge Lab.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct SocialSecurityLabResult {
    pub is_couple: bool,
    pub selected_primary_age: u16,
    pub selected_partner_age: Option<u16>,
    pub primary_benefit_factor: f64,
    pub partner_benefit_factor: Option<f64>,
    pub primary_monthly_benefit: f64,
    pub partner_monthly_benefit: f64,
    pub spousal_top_up_monthly: f64,
    pub optimal_primary_age: u16,
    pub optimal_partner_age: Option<u16>,
    pub optimal_expected_pv: f64,
    pub optimal_pv_gain_vs_62: f64,
    pub selected_expected_pv: f64,
    pub baseline_62_expected_pv: f64,
    pub baseline_67_expected_pv: f64,
    pub pv_gain_vs_62: f64,
    pub pv_gain_vs_67: f64,
    pub breakeven_age_vs_62: Option<f64>,
    pub prob_survive_breakeven: Option<f64>,
    pub survivor_monthly_benefit: f64,
    pub survivor_monthly_gain_vs_62: f64,
    pub bridge_cost_needed: f64,
    pub bridge_cost_treasury_ladder: f64,
    pub bridge_cost_portfolio: f64,
    pub bridge_years: u16,
    pub effective_ss_tax_rate: f64,
    pub cumulative_series: Vec<CumulativeSsPoint>,
    pub age_grid: Vec<SsAgeGridEntry>,
}

pub(super) fn validate_lab_input(input: &SocialSecurityLabInput) -> Result<(), EngineError> {
    for (name, age) in [
        ("current_age", input.current_age),
        ("target_retirement_age", input.target_retirement_age),
    ] {
        if !(18..=95).contains(&age) {
            return Err(EngineError::int_out_of_range(name, i64::from(age), 18, 95));
        }
    }
    check_claim_age("primary_claim_age", input.primary_claim_age)?;
    check_f64_bound(
        "primary_pia_monthly",
        input.primary_pia_monthly,
        0.0,
        20_000.0,
    )?;
    check_f64_bound(
        "primary_health_multiplier",
        input.primary_health_multiplier,
        MIN_HEALTH_MULT,
        MAX_HEALTH_MULT,
    )?;
    if let Some(p) = &input.partner {
        if !(18..=95).contains(&p.current_age) {
            return Err(EngineError::int_out_of_range(
                "partner.current_age",
                i64::from(p.current_age),
                18,
                95,
            ));
        }
        check_claim_age("partner.claim_age", p.claim_age)?;
        check_f64_bound("partner.pia_monthly", p.pia_monthly, 0.0, 20_000.0)?;
        check_f64_bound(
            "partner.health_multiplier",
            p.health_multiplier,
            MIN_HEALTH_MULT,
            MAX_HEALTH_MULT,
        )?;
    }
    check_f64_bound("real_rate", input.real_rate, -0.02, 0.12)?;
    check_f64_bound(
        "portfolio_real_return",
        input.portfolio_real_return,
        -0.02,
        0.15,
    )?;
    check_f64_bound("marginal_tax_rate", input.marginal_tax_rate, 0.0, 0.50)?;
    check_f64_bound("state_tax_rate", input.state_tax_rate, 0.0, 0.20)?;
    check_f64_bound(
        "other_taxable_income",
        input.other_taxable_income,
        0.0,
        5_000_000.0,
    )?;
    check_f64_bound("benefit_cut_rate", input.benefit_cut_rate, 0.0, 0.50)?;
    Ok(())
}
