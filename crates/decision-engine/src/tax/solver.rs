//! Annual full-detail federal + state + NIIT + IRMAA tax calculator and re-exported
//! monotonic after-tax withdrawal solver across Traditional, Taxable, and Roth buckets.

use crate::tax::brackets::{
    compute_bracket_headroom, compute_ltcg_tax, compute_niit, compute_ordinary_income_tax,
    compute_state_tax, next_dollar_ordinary_rate, standard_deduction,
};
use crate::tax::rmd_irmaa::{
    headroom_before_next_irmaa_cliff, irmaa_tier_for_magi, medicare_covered_persons,
};
use crate::tax::ss_tax::compute_taxable_social_security;
use crate::tax::state_taxes::{compute_state_tax_detailed, StateTaxEvalInput};
use crate::types::{TaxConfig, TaxRegimeMode, ZERO_BAL_EPS};

pub use crate::tax::solver_types::{
    AnnualTaxBreakdown, AnnualTaxCore, AnnualTaxInput, AnnualWithdrawalResult,
    WithdrawalSolveRequest,
};
pub use crate::tax::withdrawal::{solve_after_tax_withdrawal, solve_after_tax_withdrawal_request};

#[inline]
fn clean_non_neg(v: f64) -> f64 {
    if v.is_finite() {
        v.max(0.0)
    } else {
        0.0
    }
}

/// Zero-allocation annual tax evaluator (hot path for Monte Carlo and withdrawal root-finding).
#[must_use]
pub fn compute_annual_tax_core(input: &AnnualTaxInput, config: &TaxConfig) -> AnnualTaxCore {
    let ord = clean_non_neg(input.ordinary_income);
    let ltcg = clean_non_neg(input.ltcg_income);
    let ss_gross = clean_non_neg(input.ss_gross);
    let other_nii = clean_non_neg(input.other_net_investment_income);
    let gross_income = ord + ltcg + ss_gross;

    if config.regime_mode == TaxRegimeMode::Flat {
        let flat_rate = if config.flat_effective_rate.is_finite() {
            config.flat_effective_rate.clamp(0.0, 0.90)
        } else {
            0.0
        };
        let fed_ord = ord * flat_rate;
        let eff_rate = if gross_income > ZERO_BAL_EPS {
            fed_ord / gross_income
        } else {
            0.0
        };
        return AnnualTaxCore {
            gross_income,
            magi: ord + ltcg,
            standard_deduction: 0.0,
            taxable_ss: 0.0,
            taxable_ss_fraction: 0.0,
            ss_torpedo_inclusion: 0.0,
            taxable_ordinary_income: ord,
            taxable_ltcg_income: ltcg,
            total_taxable_income: ord + ltcg,
            federal_ordinary_tax: fed_ord,
            federal_ltcg_tax: 0.0,
            niit_tax: 0.0,
            federal_total_tax: fed_ord,
            state_taxable_income: 0.0,
            state_tax: 0.0,
            irmaa_surcharge: 0.0,
            irmaa_tier: 0,
            total_tax: fed_ord,
            marginal_ordinary_rate: flat_rate,
            effective_marginal_rate: flat_rate,
            effective_tax_rate: eff_rate,
        };
    }

    let other_magi = ord + ltcg;
    let ss_res = compute_taxable_social_security(
        ss_gross,
        other_magi,
        config.filing_status,
        config.state_taxes_social_security,
    );
    let magi = other_magi + ss_res.taxable_ss;
    let std_ded = standard_deduction(config.filing_status, input.primary_age, input.partner_age);

    let gross_ordinary_with_ss = ord + ss_res.taxable_ss;
    let taxable_ordinary = (gross_ordinary_with_ss - std_ded).max(0.0);
    let unused_ded = (std_ded - gross_ordinary_with_ss).max(0.0);
    let taxable_ltcg = (ltcg - unused_ded).max(0.0);
    let total_taxable = taxable_ordinary + taxable_ltcg;

    let (fed_ord_tax, marginal_ord_rate) = compute_ordinary_income_tax(taxable_ordinary, config);
    let (fed_ltcg_tax, _) = compute_ltcg_tax(taxable_ordinary, taxable_ltcg, config);
    let nii = ltcg + other_nii;
    let niit_tax = compute_niit(magi, nii, config);
    let federal_total_tax = fed_ord_tax + fed_ltcg_tax + niit_tax;

    let local_rate = clean_non_neg(config.local_tax_rate).min(0.20);
    let (state_taxable_income, state_tax, state_marginal_on_ord) =
        if let Some(state_code) = config.state_code {
            let (ret_ord, next_is_ret) = match input.retirement_ordinary_income {
                None => (ord, true),
                Some(r) => {
                    let cleaned = clean_non_neg(r).min(ord);
                    (cleaned, ord > ZERO_BAL_EPS && cleaned >= ord - ZERO_BAL_EPS)
                }
            };
            let st = compute_state_tax_detailed(&StateTaxEvalInput {
                state_code,
                filing_status: config.filing_status,
                ordinary_income: ord,
                retirement_ordinary_income: ret_ord,
                ltcg_income: ltcg,
                ss_gross,
                federal_taxable_ss: ss_res.taxable_ss,
                federal_agi: magi,
                primary_age: input.primary_age,
                partner_age: input.partner_age,
                local_tax_rate: local_rate,
                next_dollar_is_retirement: Some(next_is_ret),
            });
            let st_marg = st.marginal_ordinary_rate
                + ss_res.torpedo_marginal_inclusion
                    * (st.ss_marginal_tax_rate + st.agi_phaseout_marginal_rate);
            (
                st.state_taxable_income,
                st.total_state_and_local_tax,
                st_marg,
            )
        } else {
            let state_gross = other_magi + ss_res.state_taxable_ss;
            let state_taxable = (state_gross - std_ded).max(0.0);
            let base_state_tax = compute_state_tax(state_taxable, config);
            let st_tax = if local_rate > 0.0 {
                base_state_tax + state_taxable * local_rate
            } else {
                base_state_tax
            };
            let base_rate = if config.state_tax_rate.is_finite() {
                config.state_tax_rate.clamp(0.0, 0.50)
            } else {
                0.0
            };
            let combined_rate = base_rate + local_rate;
            let st_marg = if state_gross > std_ded {
                combined_rate
                    * if config.state_taxes_social_security {
                        1.0 + ss_res.torpedo_marginal_inclusion
                    } else {
                        1.0
                    }
            } else {
                0.0
            };
            (state_taxable, st_tax, st_marg)
        };

    let covered = medicare_covered_persons(input.primary_age, input.partner_age);
    let (irmaa_surcharge, irmaa_tier) = if config.include_irmaa && covered > 0 {
        let lookback = input.irmaa_lookback_magi.unwrap_or(magi);
        let tier = irmaa_tier_for_magi(lookback, config.filing_status);
        (
            tier.annual_surcharge_per_person * f64::from(covered),
            tier.tier_index,
        )
    } else {
        (0.0, 0)
    };

    let total_tax = federal_total_tax + state_tax + irmaa_surcharge;
    let effective_tax_rate = if gross_income > ZERO_BAL_EPS {
        total_tax / gross_income
    } else {
        0.0
    };

    // Next-dollar effective marginal rate on ordinary income (accounting for standard deduction,
    // Social Security 50%/85% torpedo amplification, and progressive/flat state + local tax).
    let next_fed_rate =
        if gross_ordinary_with_ss + (1.0 + ss_res.torpedo_marginal_inclusion) > std_ded {
            next_dollar_ordinary_rate(taxable_ordinary, config)
        } else {
            0.0
        };
    let effective_marginal_rate = (next_fed_rate * (1.0 + ss_res.torpedo_marginal_inclusion)
        + state_marginal_on_ord)
        .clamp(0.0, 0.99);

    AnnualTaxCore {
        gross_income,
        magi,
        standard_deduction: std_ded,
        taxable_ss: ss_res.taxable_ss,
        taxable_ss_fraction: ss_res.taxable_fraction,
        ss_torpedo_inclusion: ss_res.torpedo_marginal_inclusion,
        taxable_ordinary_income: taxable_ordinary,
        taxable_ltcg_income: taxable_ltcg,
        total_taxable_income: total_taxable,
        federal_ordinary_tax: fed_ord_tax,
        federal_ltcg_tax: fed_ltcg_tax,
        niit_tax,
        federal_total_tax,
        state_taxable_income,
        state_tax,
        irmaa_surcharge,
        irmaa_tier,
        total_tax,
        marginal_ordinary_rate: marginal_ord_rate,
        effective_marginal_rate,
        effective_tax_rate,
    }
}

/// Full-detail annual tax breakdown (exact federal ordinary, LTCG, NIIT, taxable SS,
/// state tax, IRMAA surcharge, marginal/effective rates, and per-bracket headroom).
#[must_use]
pub fn compute_annual_tax(input: &AnnualTaxInput, config: &TaxConfig) -> AnnualTaxBreakdown {
    let core = compute_annual_tax_core(input, config);
    let bracket_headroom = if config.regime_mode == TaxRegimeMode::Flat {
        Vec::new()
    } else {
        compute_bracket_headroom(core.taxable_ordinary_income, config)
    };
    let headroom_to_next_bracket = bracket_headroom
        .iter()
        .find(|b| b.remaining_room > 0.0)
        .map_or(0.0, |b| b.remaining_room);
    let headroom_to_next_irmaa_cliff = if config.regime_mode == TaxRegimeMode::Flat {
        None
    } else {
        headroom_before_next_irmaa_cliff(core.magi, config.filing_status)
    };

    AnnualTaxBreakdown {
        gross_income: core.gross_income,
        magi: core.magi,
        standard_deduction: core.standard_deduction,
        taxable_ss: core.taxable_ss,
        taxable_ss_fraction: core.taxable_ss_fraction,
        ss_torpedo_inclusion: core.ss_torpedo_inclusion,
        taxable_ordinary_income: core.taxable_ordinary_income,
        taxable_ltcg_income: core.taxable_ltcg_income,
        total_taxable_income: core.total_taxable_income,
        federal_ordinary_tax: core.federal_ordinary_tax,
        federal_ltcg_tax: core.federal_ltcg_tax,
        niit_tax: core.niit_tax,
        federal_total_tax: core.federal_total_tax,
        state_taxable_income: core.state_taxable_income,
        state_tax: core.state_tax,
        irmaa_surcharge: core.irmaa_surcharge,
        irmaa_tier: core.irmaa_tier,
        total_tax: core.total_tax,
        marginal_ordinary_rate: core.marginal_ordinary_rate,
        effective_marginal_rate: core.effective_marginal_rate,
        effective_tax_rate: core.effective_tax_rate,
        headroom_to_next_bracket,
        headroom_to_next_irmaa_cliff,
        bracket_headroom,
    }
}
