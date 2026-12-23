//! 2026 U.S. state & DC progressive/flat individual income tax evaluator.
//!
//! Zero runtime I/O: all 51 jurisdiction schedules are embedded at compile time from
//! `crates/decision-engine/data/state_taxes_2026.json` and initialized once via `OnceLock`.

use std::sync::OnceLock;

use serde::Deserialize;

use crate::tax::state_tax_rules::{
    clean_non_neg, eval_brackets, eval_deduction_or_credit, eval_retirement_exclusion,
    eval_social_security, eval_stacked_brackets, next_bracket_rate,
};
use crate::types::{FilingStatus, ZERO_BAL_EPS};

pub use crate::tax::state_tax_types::{
    DeductionOrCredit, LtcgRule, ParseStateCodeError, PhaseoutRule, RetirementIncomeRule,
    SocialSecurityRule, StateBracket, StateCode, StateTaxEvalInput, StateTaxEvalResult,
    StateTaxRegime, StateTaxSchedule, StateTaxSummary, ALL_STATE_CODES,
};

const STATE_TAXES_2026_JSON: &str = include_str!("../../data/state_taxes_2026.json");

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct StateTaxDatasetFile {
    states: Vec<StateTaxSchedule>,
}

static STATE_SCHEDULES: OnceLock<Vec<StateTaxSchedule>> = OnceLock::new();

fn schedules() -> &'static [StateTaxSchedule] {
    STATE_SCHEDULES.get_or_init(|| {
        let parsed: StateTaxDatasetFile = serde_json::from_str(STATE_TAXES_2026_JSON)
            .expect("embedded state_taxes_2026.json must parse cleanly");
        let mut ordered: Vec<Option<StateTaxSchedule>> = vec![None; ALL_STATE_CODES.len()];
        for schedule in parsed.states {
            let idx = schedule.code.index();
            ordered[idx] = Some(schedule);
        }
        ordered
            .into_iter()
            .enumerate()
            .map(|(idx, slot)| {
                slot.unwrap_or_else(|| {
                    panic!(
                        "missing embedded 2026 schedule for {:?}",
                        ALL_STATE_CODES[idx]
                    )
                })
            })
            .collect()
    })
}

/// Return the embedded 2026 tax schedule for `code` in O(1) time with zero allocations.
#[must_use]
pub fn get_state_tax_schedule(code: StateCode) -> &'static StateTaxSchedule {
    &schedules()[code.index()]
}

/// Return concise UI/dropdown summaries for all 50 states + DC in alphabetical order by name.
#[must_use]
pub fn list_state_tax_summaries() -> Vec<StateTaxSummary> {
    schedules()
        .iter()
        .map(|s| StateTaxSummary {
            code: s.code,
            name: s.name.clone(),
            regime: s.regime,
            top_marginal_rate: s.top_marginal_rate,
            taxes_social_security_note: s.taxes_social_security_note.clone(),
            retirement_income_note: s.retirement_income_note.clone(),
        })
        .collect()
}

fn eval_no_wage_tax_state(
    schedule: &StateTaxSchedule,
    ret_ord: f64,
    ltcg: f64,
) -> StateTaxEvalResult {
    if let LtcgRule::WaCapitalGainsSurtax {
        standard_deduction,
        base_rate,
        high_threshold,
        high_rate,
    } = schedule.ltcg_rule
    {
        let wa_taxable = (ltcg - standard_deduction).max(0.0);
        let tier1 = wa_taxable.min(high_threshold);
        let tier2 = (wa_taxable - high_threshold).max(0.0);
        let wa_tax = tier1 * base_rate + tier2 * high_rate;
        let marg_ltcg = if ltcg < standard_deduction {
            0.0
        } else if wa_taxable < high_threshold {
            base_rate
        } else {
            high_rate
        };
        return StateTaxEvalResult {
            state_code: schedule.code,
            state_taxable_ordinary: 0.0,
            state_taxable_ltcg: wa_taxable,
            state_taxable_ss: 0.0,
            state_taxable_income: wa_taxable,
            retirement_exclusion_used: ret_ord,
            standard_deduction_used: ltcg.min(standard_deduction),
            personal_exemption_used: 0.0,
            credits_used: 0.0,
            state_income_tax: wa_tax,
            local_income_tax: 0.0,
            total_state_and_local_tax: wa_tax,
            marginal_ordinary_rate: 0.0,
            marginal_ltcg_rate: marg_ltcg,
            ss_marginal_tax_rate: 0.0,
            agi_phaseout_marginal_rate: 0.0,
        };
    }

    StateTaxEvalResult {
        state_code: schedule.code,
        state_taxable_ordinary: 0.0,
        state_taxable_ltcg: 0.0,
        state_taxable_ss: 0.0,
        state_taxable_income: 0.0,
        retirement_exclusion_used: ret_ord,
        standard_deduction_used: 0.0,
        personal_exemption_used: 0.0,
        credits_used: 0.0,
        state_income_tax: 0.0,
        local_income_tax: 0.0,
        total_state_and_local_tax: 0.0,
        marginal_ordinary_rate: 0.0,
        marginal_ltcg_rate: 0.0,
        ss_marginal_tax_rate: 0.0,
        agi_phaseout_marginal_rate: 0.0,
    }
}

/// Evaluate 2026 state (and optional local) income tax for any of the 50 U.S. states or DC.
#[must_use]
pub fn compute_state_tax_detailed(input: &StateTaxEvalInput) -> StateTaxEvalResult {
    compute_state_tax_detailed_with_schedule(get_state_tax_schedule(input.state_code), input)
}

/// Zero-allocation evaluator using a pre-resolved `&StateTaxSchedule` (hot path for withdrawal solver).
#[must_use]
pub(crate) fn compute_state_tax_detailed_with_schedule(
    schedule: &StateTaxSchedule,
    input: &StateTaxEvalInput,
) -> StateTaxEvalResult {
    let ord = clean_non_neg(input.ordinary_income);
    let ret_ord = clean_non_neg(input.retirement_ordinary_income).min(ord);
    let non_ret_ord = (ord - ret_ord).max(0.0);
    let ltcg = clean_non_neg(input.ltcg_income);
    let ss_gross = clean_non_neg(input.ss_gross);
    let fed_tax_ss = clean_non_neg(input.federal_taxable_ss).min(ss_gross);
    let agi = if input.federal_agi.is_finite() && input.federal_agi > 0.0 {
        input.federal_agi
    } else {
        ord + ltcg + fed_tax_ss
    };
    let local_rate = clean_non_neg(input.local_tax_rate).min(0.20);

    if schedule.regime == StateTaxRegime::None {
        return eval_no_wage_tax_state(schedule, ret_ord, ltcg);
    }

    let eff_age = match input.filing_status {
        FilingStatus::Single => input.primary_age,
        FilingStatus::Mfj => input
            .primary_age
            .max(input.partner_age.unwrap_or(input.primary_age)),
    };
    let next_is_ret = input
        .next_dollar_is_retirement
        .unwrap_or(ord > ZERO_BAL_EPS && ret_ord >= ord - ZERO_BAL_EPS);

    let (ret_excl, d_ord_taxable) = eval_retirement_exclusion(
        schedule.retirement_income_rule,
        input.filing_status,
        ret_ord,
        eff_age,
        agi,
        next_is_ret,
    );
    let taxable_ord_pre_ded = non_ret_ord + (ret_ord - ret_excl);

    let ss_eval = eval_social_security(
        schedule.social_security_rule,
        input.filing_status,
        ss_gross,
        fed_tax_ss,
        agi,
        eff_age,
        ret_excl,
        schedule.top_marginal_rate,
    );

    let (std_dc, exemp_dc, brackets) = match input.filing_status {
        FilingStatus::Single => (
            schedule.standard_deduction_single,
            schedule.personal_exemption_single,
            schedule.single_brackets.as_slice(),
        ),
        FilingStatus::Mfj => (
            schedule.standard_deduction_mfj,
            schedule.personal_exemption_mfj,
            schedule.mfj_brackets.as_slice(),
        ),
    };

    let (std_ded, std_cred, d_std_ded_red, d_std_cred_red) = eval_deduction_or_credit(
        std_dc,
        schedule.standard_deduction_phaseout,
        input.filing_status,
        agi,
    );
    let (exemp_ded, exemp_cred, d_exemp_ded_red, d_exemp_cred_red) = eval_deduction_or_credit(
        exemp_dc,
        schedule.personal_exemption_phaseout,
        input.filing_status,
        agi,
    );

    let senior_spouses = match input.filing_status {
        FilingStatus::Single => f64::from(u8::from(input.primary_age >= 65)),
        FilingStatus::Mfj => {
            f64::from(u8::from(input.primary_age >= 65))
                + f64::from(u8::from(input.partner_age.is_some_and(|p| p >= 65)))
        }
    };
    let total_ded =
        std_ded + exemp_ded + schedule.senior_deduction_per_65_plus.max(0.0) * senior_spouses;

    let gross_ord_ss = taxable_ord_pre_ded + ss_eval.state_ss;
    let state_taxable_ord = (gross_ord_ss - total_ded).max(0.0);
    let unused_ded = (total_ded - gross_ord_ss).max(0.0);

    let (state_taxable_ltcg, bracket_tax, ltcg_surtax, d_ltcg_factor, pref_ltcg_rate) =
        match &schedule.ltcg_rule {
            LtcgRule::Exempt | LtcgRule::WaCapitalGainsSurtax { .. } => (
                0.0,
                eval_brackets(brackets, state_taxable_ord),
                0.0,
                0.0,
                None,
            ),
            LtcgRule::TaxedOrdinary => {
                let tax_ltcg = (ltcg - unused_ded).max(0.0);
                (
                    tax_ltcg,
                    eval_brackets(brackets, state_taxable_ord + tax_ltcg),
                    0.0,
                    1.0,
                    None,
                )
            }
            LtcgRule::PartialExclusion { exclusion_pct } => {
                let keep = (1.0 - exclusion_pct.clamp(0.0, 1.0)).clamp(0.0, 1.0);
                let tax_ltcg = (ltcg * keep - unused_ded).max(0.0);
                (
                    tax_ltcg,
                    eval_brackets(brackets, state_taxable_ord + tax_ltcg),
                    0.0,
                    keep,
                    None,
                )
            }
            LtcgRule::PreferentialSchedule {
                single_brackets,
                mfj_brackets,
            } => {
                let pref = match input.filing_status {
                    FilingStatus::Single => single_brackets.as_slice(),
                    FilingStatus::Mfj => mfj_brackets.as_slice(),
                };
                let tax_ltcg = (ltcg - unused_ded).max(0.0);
                let ord_tax = eval_brackets(brackets, state_taxable_ord);
                let cg_tax = eval_stacked_brackets(pref, state_taxable_ord, tax_ltcg);
                let next_pref = if gross_ord_ss + ltcg >= total_ded {
                    next_bracket_rate(pref, state_taxable_ord + tax_ltcg)
                } else {
                    0.0
                };
                (tax_ltcg, ord_tax + cg_tax, 0.0, 1.0, Some(next_pref))
            }
            LtcgRule::OrdinaryWithSurtax {
                surtax_rate,
                single_threshold,
                mfj_threshold,
                threshold_on_agi,
            } => {
                let tax_ltcg = (ltcg - unused_ded).max(0.0);
                let tax = eval_brackets(brackets, state_taxable_ord + tax_ltcg);
                let thresh = match input.filing_status {
                    FilingStatus::Single => *single_threshold,
                    FilingStatus::Mfj => *mfj_threshold,
                };
                let surtax = if *threshold_on_agi {
                    if agi > thresh {
                        ltcg * *surtax_rate
                    } else {
                        0.0
                    }
                } else {
                    (ltcg - thresh).max(0.0) * *surtax_rate
                };
                (tax_ltcg, tax, surtax, 1.0, None)
            }
        };

    let state_taxable_income = state_taxable_ord + state_taxable_ltcg;
    let raw_state_tax = bracket_tax + ltcg_surtax;
    let total_credits = std_cred + exemp_cred + ss_eval.utah_credit;
    let credits_used = raw_state_tax.min(total_credits);
    let state_income_tax = (raw_state_tax - credits_used).max(0.0);
    let local_income_tax = state_taxable_income * local_rate;
    let total_state_and_local_tax = state_income_tax + local_income_tax;

    // Next-dollar analytical marginal rates (smooth derivatives excluding point-measure cliffs)
    let credits_binding = raw_state_tax >= total_credits - ZERO_BAL_EPS;
    let above_ded_ord = gross_ord_ss + (ltcg * d_ltcg_factor) >= total_ded;
    let raw_next_ord_bracket = if let Some(pref_r) = pref_ltcg_rate {
        if !above_ded_ord {
            0.0
        } else if gross_ord_ss < total_ded {
            pref_r
        } else {
            let ord_r = next_bracket_rate(brackets, state_taxable_ord);
            let stack_shift = if state_taxable_ltcg > ZERO_BAL_EPS {
                let pref = match &schedule.ltcg_rule {
                    LtcgRule::PreferentialSchedule {
                        single_brackets,
                        mfj_brackets,
                    } => match input.filing_status {
                        FilingStatus::Single => single_brackets.as_slice(),
                        FilingStatus::Mfj => mfj_brackets.as_slice(),
                    },
                    _ => &[],
                };
                pref_r - next_bracket_rate(pref, state_taxable_ord)
            } else {
                0.0
            };
            (ord_r + stack_shift).max(0.0)
        }
    } else if above_ded_ord {
        next_bracket_rate(brackets, state_taxable_income)
    } else {
        0.0
    };
    let eff_ord_unit_rate = (if credits_binding {
        raw_next_ord_bracket
    } else {
        0.0
    }) + if above_ded_ord { local_rate } else { 0.0 };

    let d_agi_cred_tax = if credits_binding {
        d_std_cred_red + d_exemp_cred_red + ss_eval.d_utah_credit_d_agi_reduction
    } else {
        0.0
    };
    let agi_phaseout_marginal_rate = ((d_std_ded_red + d_exemp_ded_red + ss_eval.d_state_ss_d_agi)
        * eff_ord_unit_rate
        + d_agi_cred_tax)
        .max(0.0);

    let marginal_ordinary_rate =
        (d_ord_taxable * eff_ord_unit_rate + agi_phaseout_marginal_rate).clamp(0.0, 0.99);
    let ss_marginal_tax_rate = if credits_binding {
        (ss_eval.d_state_ss_d_fed_ss * eff_ord_unit_rate - ss_eval.d_utah_credit_d_fed_ss).max(0.0)
    } else if above_ded_ord {
        ss_eval.d_state_ss_d_fed_ss * local_rate
    } else {
        0.0
    };

    let ltcg_surtax_marg = match &schedule.ltcg_rule {
        LtcgRule::OrdinaryWithSurtax {
            surtax_rate,
            single_threshold,
            mfj_threshold,
            threshold_on_agi,
        } if credits_binding => {
            let thresh = match input.filing_status {
                FilingStatus::Single => *single_threshold,
                FilingStatus::Mfj => *mfj_threshold,
            };
            let active = if *threshold_on_agi {
                agi > thresh
            } else {
                ltcg >= thresh
            };
            if active {
                *surtax_rate
            } else {
                0.0
            }
        }
        _ => 0.0,
    };

    let direct_ltcg_rate = if let Some(pref_r) = pref_ltcg_rate {
        (if credits_binding { pref_r } else { 0.0 })
            + if gross_ord_ss + ltcg >= total_ded {
                local_rate
            } else {
                0.0
            }
    } else {
        d_ltcg_factor * eff_ord_unit_rate + ltcg_surtax_marg
    };
    let marginal_ltcg_rate = (direct_ltcg_rate + agi_phaseout_marginal_rate).clamp(0.0, 0.99);

    StateTaxEvalResult {
        state_code: schedule.code,
        state_taxable_ordinary: state_taxable_ord,
        state_taxable_ltcg,
        state_taxable_ss: ss_eval.state_ss,
        state_taxable_income,
        retirement_exclusion_used: ret_excl,
        standard_deduction_used: std_ded,
        personal_exemption_used: exemp_ded,
        credits_used,
        state_income_tax,
        local_income_tax,
        total_state_and_local_tax,
        marginal_ordinary_rate,
        marginal_ltcg_rate,
        ss_marginal_tax_rate,
        agi_phaseout_marginal_rate,
    }
}
