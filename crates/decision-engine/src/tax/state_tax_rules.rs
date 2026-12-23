//! Pure bracket, deduction/credit, retirement exclusion, and Social Security rule evaluators
//! used internally by `tax::state_taxes`.

use crate::tax::state_tax_types::{
    DeductionOrCredit, PhaseoutRule, RetirementIncomeRule, SocialSecurityRule, StateBracket,
};
use crate::types::{FilingStatus, ZERO_BAL_EPS};

#[inline]
pub(crate) fn clean_non_neg(v: f64) -> f64 {
    if v.is_finite() {
        v.max(0.0)
    } else {
        0.0
    }
}

#[inline]
pub(crate) fn eval_brackets(brackets: &[StateBracket], taxable: f64) -> f64 {
    if brackets.is_empty() || !taxable.is_finite() || taxable <= 0.0 {
        return 0.0;
    }
    let mut tax = 0.0;
    for (idx, br) in brackets.iter().enumerate() {
        if taxable <= br.floor {
            break;
        }
        let upper = brackets.get(idx + 1).map_or(f64::INFINITY, |n| n.floor);
        let slice = taxable.min(upper) - br.floor;
        if slice > 0.0 {
            tax += slice * br.rate;
        }
    }
    tax
}

#[inline]
pub(crate) fn next_bracket_rate(brackets: &[StateBracket], taxable: f64) -> f64 {
    if brackets.is_empty() || !taxable.is_finite() || taxable < 0.0 {
        return 0.0;
    }
    let mut rate = brackets[0].rate;
    for br in brackets {
        if taxable >= br.floor {
            rate = br.rate;
        } else {
            break;
        }
    }
    rate
}

#[inline]
pub(crate) fn eval_stacked_brackets(brackets: &[StateBracket], base_ord: f64, ltcg: f64) -> f64 {
    if brackets.is_empty() || !ltcg.is_finite() || ltcg <= 0.0 {
        return 0.0;
    }
    let start = base_ord.max(0.0);
    eval_brackets(brackets, start + ltcg) - eval_brackets(brackets, start)
}

#[inline]
pub(crate) fn eval_deduction_or_credit(
    dc: DeductionOrCredit,
    phaseout: Option<PhaseoutRule>,
    filing_status: FilingStatus,
    agi: f64,
) -> (f64, f64, f64, f64) {
    let apply_phaseout = |base: f64| -> (f64, f64) {
        let Some(po) = phaseout else {
            return (base, 0.0);
        };
        let start = match filing_status {
            FilingStatus::Single => po.single_start,
            FilingStatus::Mfj => po.mfj_start,
        };
        let reduction = ((agi - start).max(0.0) * po.rate).min(base);
        let eff = (base - reduction).max(0.0);
        let slope = if agi >= start && eff > 0.0 {
            po.rate
        } else {
            0.0
        };
        (eff, slope)
    };

    match dc {
        DeductionOrCredit::None => (0.0, 0.0, 0.0, 0.0),
        DeductionOrCredit::Deduction { amount } => {
            let (eff, slope) = apply_phaseout(amount.max(0.0));
            (eff, 0.0, slope, 0.0)
        }
        DeductionOrCredit::Credit { amount } => {
            let (eff, slope) = apply_phaseout(amount.max(0.0));
            (0.0, eff, 0.0, slope)
        }
    }
}

#[inline]
pub(crate) fn eval_retirement_exclusion(
    rule: RetirementIncomeRule,
    filing_status: FilingStatus,
    ret_ord: f64,
    eff_age: u16,
    agi: f64,
    next_is_retirement: bool,
) -> (f64, f64) {
    if !next_is_retirement {
        let excl = match rule {
            RetirementIncomeRule::TaxedOrdinary => 0.0,
            RetirementIncomeRule::FullyExempt => ret_ord,
            RetirementIncomeRule::ExemptAtAge { min_age } => {
                if eff_age >= min_age {
                    ret_ord
                } else {
                    0.0
                }
            }
            RetirementIncomeRule::CappedExclusion { .. } => {
                ret_ord.min(retirement_cap(rule, filing_status, eff_age, agi))
            }
        };
        return (excl, 1.0);
    }

    match rule {
        RetirementIncomeRule::TaxedOrdinary => (0.0, 1.0),
        RetirementIncomeRule::FullyExempt => (ret_ord, 0.0),
        RetirementIncomeRule::ExemptAtAge { min_age } => {
            if eff_age >= min_age {
                (ret_ord, 0.0)
            } else {
                (0.0, 1.0)
            }
        }
        RetirementIncomeRule::CappedExclusion { .. } => {
            let cap = retirement_cap(rule, filing_status, eff_age, agi);
            let excl = ret_ord.min(cap);
            let d_taxable = if ret_ord < cap { 0.0 } else { 1.0 };
            (excl, d_taxable)
        }
    }
}

#[inline]
fn retirement_cap(
    rule: RetirementIncomeRule,
    filing_status: FilingStatus,
    eff_age: u16,
    agi: f64,
) -> f64 {
    let RetirementIncomeRule::CappedExclusion {
        min_age,
        single_cap,
        mfj_cap,
        senior_age,
        senior_single_cap,
        senior_mfj_cap,
        agi_limit_single,
        agi_limit_mfj,
    } = rule
    else {
        return 0.0;
    };
    let agi_limit = match filing_status {
        FilingStatus::Single => agi_limit_single,
        FilingStatus::Mfj => agi_limit_mfj,
    };
    if agi_limit.is_some_and(|lim| agi > lim) || eff_age < min_age {
        return 0.0;
    }
    if senior_age.is_some_and(|sa| eff_age >= sa) {
        match filing_status {
            FilingStatus::Single => senior_single_cap.unwrap_or(single_cap),
            FilingStatus::Mfj => senior_mfj_cap.unwrap_or(mfj_cap),
        }
    } else {
        match filing_status {
            FilingStatus::Single => single_cap,
            FilingStatus::Mfj => mfj_cap,
        }
    }
}

pub(crate) struct SsEval {
    pub state_ss: f64,
    pub utah_credit: f64,
    pub d_state_ss_d_fed_ss: f64,
    pub d_state_ss_d_agi: f64,
    pub d_utah_credit_d_agi_reduction: f64,
    pub d_utah_credit_d_fed_ss: f64,
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_social_security(
    rule: SocialSecurityRule,
    filing_status: FilingStatus,
    ss_gross: f64,
    fed_tax_ss: f64,
    agi: f64,
    eff_age: u16,
    ret_excl: f64,
    top_rate: f64,
) -> SsEval {
    let zero = SsEval {
        state_ss: 0.0,
        utah_credit: 0.0,
        d_state_ss_d_fed_ss: 0.0,
        d_state_ss_d_agi: 0.0,
        d_utah_credit_d_agi_reduction: 0.0,
        d_utah_credit_d_fed_ss: 0.0,
    };
    if ss_gross <= ZERO_BAL_EPS || fed_tax_ss <= ZERO_BAL_EPS {
        return zero;
    }

    match rule {
        SocialSecurityRule::Exempt => zero,
        SocialSecurityRule::TaxedFederal => SsEval {
            state_ss: fed_tax_ss,
            d_state_ss_d_fed_ss: 1.0,
            ..zero
        },
        SocialSecurityRule::AgiPhaseout {
            single_threshold,
            mfj_threshold,
            phaseout_width,
            full_exempt_age,
            min_age_for_exemption,
            max_taxable_gross_share,
            above_threshold_cap,
        } => {
            if full_exempt_age.is_some_and(|a| eff_age >= a) {
                return zero;
            }
            if min_age_for_exemption.is_some_and(|a| eff_age < a) {
                return SsEval {
                    state_ss: fed_tax_ss,
                    d_state_ss_d_fed_ss: 1.0,
                    ..zero
                };
            }
            let thresh = match filing_status {
                FilingStatus::Single => single_threshold,
                FilingStatus::Mfj => mfj_threshold,
            };
            if phaseout_width > 0.0 {
                if agi < thresh {
                    return zero;
                }
                let frac = ((agi - thresh) / phaseout_width).clamp(0.0, 1.0);
                let d_agi = if agi < thresh + phaseout_width {
                    fed_tax_ss / phaseout_width
                } else {
                    0.0
                };
                SsEval {
                    state_ss: fed_tax_ss * frac,
                    d_state_ss_d_fed_ss: frac,
                    d_state_ss_d_agi: d_agi,
                    ..zero
                }
            } else {
                if agi <= thresh {
                    return zero;
                }
                let mut state_ss = fed_tax_ss;
                let mut d_fed = 1.0;
                if let Some(max_share) = max_taxable_gross_share {
                    let cap = ss_gross * max_share;
                    if state_ss >= cap {
                        state_ss = cap;
                        d_fed = 0.0;
                    }
                }
                if let Some(cap) = above_threshold_cap {
                    let household_cap = match filing_status {
                        FilingStatus::Single => cap,
                        FilingStatus::Mfj => cap * 2.0,
                    };
                    let rem = (household_cap - ret_excl).max(0.0);
                    if state_ss <= rem {
                        state_ss = 0.0;
                        d_fed = 0.0;
                    } else {
                        state_ss -= rem;
                    }
                }
                SsEval {
                    state_ss,
                    d_state_ss_d_fed_ss: d_fed,
                    ..zero
                }
            }
        }
        SocialSecurityRule::UtahCredit {
            single_threshold,
            mfj_threshold,
            phaseout_rate,
        } => {
            let thresh = match filing_status {
                FilingStatus::Single => single_threshold,
                FilingStatus::Mfj => mfj_threshold,
            };
            let base_credit = top_rate * fed_tax_ss;
            let reduction = (agi - thresh).max(0.0) * phaseout_rate;
            let utah_credit = (base_credit - reduction).max(0.0);
            let d_agi_red = if agi >= thresh && utah_credit > 0.0 {
                phaseout_rate
            } else {
                0.0
            };
            let d_fed_cred = if base_credit > reduction {
                top_rate
            } else {
                0.0
            };
            SsEval {
                state_ss: fed_tax_ss,
                utah_credit,
                d_state_ss_d_fed_ss: 1.0,
                d_state_ss_d_agi: 0.0,
                d_utah_credit_d_agi_reduction: d_agi_red,
                d_utah_credit_d_fed_ss: d_fed_cred,
            }
        }
    }
}
