//! Wire and schedule structs for the 2026 U.S. state & DC income tax engine.

use serde::{Deserialize, Serialize};

pub use crate::tax::state_code::{ParseStateCodeError, StateCode, ALL_STATE_CODES};
use crate::types::FilingStatus;

/// Broad state wage/ordinary income tax structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum StateTaxRegime {
    None,
    Flat,
    Progressive,
}

/// Single state income tax bracket slice `[floor, next_floor)` taxed at `rate`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct StateBracket {
    pub floor: f64,
    pub rate: f64,
}

/// State standard deduction or personal exemption structured either as an income deduction or tax credit.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DeductionOrCredit {
    #[default]
    None,
    Deduction {
        amount: f64,
    },
    Credit {
        amount: f64,
    },
}

/// Linear AGI phaseout applied to a state deduction or tax credit (e.g. CT exemption, UT credit).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PhaseoutRule {
    pub single_start: f64,
    pub mfj_start: f64,
    pub rate: f64,
}

/// State-level taxation rule for Social Security benefits in 2026.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SocialSecurityRule {
    Exempt,
    TaxedFederal,
    AgiPhaseout {
        single_threshold: f64,
        mfj_threshold: f64,
        phaseout_width: f64,
        #[serde(default)]
        full_exempt_age: Option<u16>,
        #[serde(default)]
        min_age_for_exemption: Option<u16>,
        #[serde(default)]
        max_taxable_gross_share: Option<f64>,
        #[serde(default)]
        above_threshold_cap: Option<f64>,
    },
    UtahCredit {
        single_threshold: f64,
        mfj_threshold: f64,
        phaseout_rate: f64,
    },
}

/// State-level taxation rule for qualified retirement plan distributions (401k/IRA/pension).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RetirementIncomeRule {
    TaxedOrdinary,
    FullyExempt,
    ExemptAtAge {
        min_age: u16,
    },
    CappedExclusion {
        min_age: u16,
        single_cap: f64,
        mfj_cap: f64,
        #[serde(default)]
        senior_age: Option<u16>,
        #[serde(default)]
        senior_single_cap: Option<f64>,
        #[serde(default)]
        senior_mfj_cap: Option<f64>,
        #[serde(default)]
        agi_limit_single: Option<f64>,
        #[serde(default)]
        agi_limit_mfj: Option<f64>,
    },
}

/// State-level taxation rule for long-term capital gains.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LtcgRule {
    TaxedOrdinary,
    Exempt,
    PartialExclusion {
        exclusion_pct: f64,
    },
    PreferentialSchedule {
        single_brackets: Vec<StateBracket>,
        mfj_brackets: Vec<StateBracket>,
    },
    OrdinaryWithSurtax {
        surtax_rate: f64,
        single_threshold: f64,
        mfj_threshold: f64,
        threshold_on_agi: bool,
    },
    WaCapitalGainsSurtax {
        standard_deduction: f64,
        base_rate: f64,
        high_threshold: f64,
        high_rate: f64,
    },
}

/// Complete 2026 statutory income tax schedule for one U.S. state or DC.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct StateTaxSchedule {
    pub code: StateCode,
    pub name: String,
    pub regime: StateTaxRegime,
    pub top_marginal_rate: f64,
    pub single_brackets: Vec<StateBracket>,
    pub mfj_brackets: Vec<StateBracket>,
    pub standard_deduction_single: DeductionOrCredit,
    pub standard_deduction_mfj: DeductionOrCredit,
    pub personal_exemption_single: DeductionOrCredit,
    pub personal_exemption_mfj: DeductionOrCredit,
    pub social_security_rule: SocialSecurityRule,
    pub retirement_income_rule: RetirementIncomeRule,
    pub ltcg_rule: LtcgRule,
    #[serde(default)]
    pub senior_deduction_per_65_plus: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standard_deduction_phaseout: Option<PhaseoutRule>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub personal_exemption_phaseout: Option<PhaseoutRule>,
    pub taxes_social_security_note: String,
    pub retirement_income_note: String,
}

/// Compact UI/dropdown summary for one U.S. state or DC.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct StateTaxSummary {
    pub code: StateCode,
    pub name: String,
    pub regime: StateTaxRegime,
    pub top_marginal_rate: f64,
    pub taxes_social_security_note: String,
    pub retirement_income_note: String,
}

/// Inputs for evaluating 2026 state (plus optional local) income tax for a single tax year.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct StateTaxEvalInput {
    pub state_code: StateCode,
    pub filing_status: FilingStatus,
    /// Total non-Social-Security ordinary income (wages + retirement distributions + interest).
    pub ordinary_income: f64,
    /// Portion of `ordinary_income` from qualified retirement distributions (401k/IRA/pension/SPIA).
    #[serde(default)]
    pub retirement_ordinary_income: f64,
    /// Realized long-term capital gains and qualified dividends.
    #[serde(default)]
    pub ltcg_income: f64,
    /// Gross annual Social Security benefits received.
    #[serde(default)]
    pub ss_gross: f64,
    /// Federally taxable portion of Social Security benefits (IRC §86).
    #[serde(default)]
    pub federal_taxable_ss: f64,
    /// Federal AGI (`ordinary_income + ltcg_income + federal_taxable_ss` when omitted or `<= 0`).
    #[serde(default)]
    pub federal_agi: f64,
    /// Primary taxpayer age during the tax year.
    pub primary_age: u16,
    /// Partner age during the tax year (`None` for single filers).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partner_age: Option<u16>,
    /// Optional additive local/municipal income tax rate (decimal, e.g. `0.03876` for NYC).
    #[serde(default)]
    pub local_tax_rate: f64,
    /// Override whether the next ordinary dollar is a qualified retirement distribution (`None` infers
    /// `true` when `retirement_ordinary_income >= ordinary_income && ordinary_income > 0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_dollar_is_retirement: Option<bool>,
}

/// Detailed 2026 state + local tax breakdown and exact next-dollar marginal rates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct StateTaxEvalResult {
    pub state_code: StateCode,
    pub state_taxable_ordinary: f64,
    pub state_taxable_ltcg: f64,
    pub state_taxable_ss: f64,
    pub state_taxable_income: f64,
    pub retirement_exclusion_used: f64,
    pub standard_deduction_used: f64,
    pub personal_exemption_used: f64,
    pub credits_used: f64,
    pub state_income_tax: f64,
    pub local_income_tax: f64,
    pub total_state_and_local_tax: f64,
    /// Direct next-dollar marginal state + local rate on ordinary income (at fixed federal taxable SS).
    pub marginal_ordinary_rate: f64,
    /// Direct next-dollar marginal state + local rate on LTCG (at fixed federal taxable SS).
    pub marginal_ltcg_rate: f64,
    /// Smooth next-dollar state + local tax change per $1 increase in `federal_taxable_ss` (via SS torpedo).
    pub ss_marginal_tax_rate: f64,
    /// Smooth next-dollar state + local tax change per $1 increase in federal AGI from continuous phaseouts
    /// (already included inside `marginal_ordinary_rate` and `marginal_ltcg_rate` at fixed `fed_ss`).
    pub agi_phaseout_marginal_rate: f64,
}
