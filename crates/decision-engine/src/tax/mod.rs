//! Full U.S. federal and optional state retirement tax engine: progressive brackets,
//! standard deduction, LTCG stacking, NIIT, provisional-income Social Security taxation,
//! SECURE 2.0 RMDs, Medicare IRMAA cliffs, after-tax gross-up solver, and Roth conversions.

pub mod brackets;
pub mod rmd_irmaa;
pub mod roth;
mod roth_step;
mod roth_types;
pub mod solver;
mod solver_types;
pub mod ss_tax;
mod state_code;
mod state_tax_rules;
mod state_tax_types;
pub mod state_taxes;
mod withdrawal;
mod withdrawal_ctx;

pub use state_taxes::{
    compute_state_tax_detailed, get_state_tax_schedule, list_state_tax_summaries,
    DeductionOrCredit, LtcgRule, ParseStateCodeError, PhaseoutRule, RetirementIncomeRule,
    SocialSecurityRule, StateBracket, StateCode, StateTaxEvalInput, StateTaxEvalResult,
    StateTaxRegime, StateTaxSchedule, StateTaxSummary, ALL_STATE_CODES,
};

pub use brackets::{
    adjusted_ltcg_rate, adjusted_ordinary_rate, bracket_cap_for_target_rate,
    compute_bracket_headroom, compute_ltcg_tax, compute_niit, compute_ordinary_income_tax,
    compute_state_tax, ltcg_brackets, niit_threshold, ordinary_brackets, standard_deduction,
    BracketHeadroom, TaxBracket, FEDERAL_ORDINARY_BRACKETS_MFJ, FEDERAL_ORDINARY_BRACKETS_SINGLE,
    LTCG_BRACKETS_MFJ, LTCG_BRACKETS_SINGLE, NIIT_RATE, NIIT_THRESHOLD_MFJ, NIIT_THRESHOLD_SINGLE,
    SENIOR_EXTRA_DEDUCTION_MFJ_PER_SPOUSE, SENIOR_EXTRA_DEDUCTION_SINGLE, STD_DEDUCTION_MFJ,
    STD_DEDUCTION_SINGLE, TAX_YEAR_ANCHOR,
};
pub use rmd_irmaa::{
    annual_irmaa_surcharge, compute_household_rmd, compute_rmd, first_irmaa_cliff,
    headroom_before_next_irmaa_cliff, irmaa_tier_for_magi, irmaa_tiers, medicare_covered_persons,
    next_irmaa_cliff_threshold, rmd_start_age, safe_irmaa_magi_cap, uniform_lifetime_divisor,
    IrmaaLookbackBuffer, IrmaaTier, IRMAA_LOOKBACK_YEARS, IRMAA_TIERS_MFJ, IRMAA_TIERS_SINGLE,
    MEDICARE_ELIGIBILITY_AGE, UNIFORM_LIFETIME_MAX_AGE, UNIFORM_LIFETIME_MIN_AGE,
    UNIFORM_LIFETIME_TABLE,
};
pub use roth::{
    evaluate_roth_conversion_lab, RothBracketSweepEntry, RothConversionLabInput,
    RothConversionLabResult, RothConversionYearRow, ROTH_SWEEP_BRACKETS_PCT,
};
pub use solver::{
    compute_annual_tax, compute_annual_tax_core, solve_after_tax_withdrawal,
    solve_after_tax_withdrawal_request, AnnualTaxBreakdown, AnnualTaxCore, AnnualTaxInput,
    AnnualWithdrawalResult, WithdrawalSolveRequest,
};
pub use ss_tax::{
    compute_taxable_social_security, max_other_magi_for_zero_ss_tax, ss_thresholds,
    SocialSecurityTaxResult, SS_BASE1_MFJ, SS_BASE1_SINGLE, SS_BASE2_MFJ, SS_BASE2_SINGLE,
};
