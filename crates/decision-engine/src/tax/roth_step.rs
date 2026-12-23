//! Single-year Roth conversion root-finding, taxable-account tax funding, and
//! terminal after-tax wealth valuation helpers (internal to `tax::roth`).

use crate::tax::brackets::adjusted_ltcg_rate;
use crate::tax::rmd_irmaa::{medicare_covered_persons, safe_irmaa_magi_cap, IRMAA_LOOKBACK_YEARS};
use crate::tax::solver::{compute_annual_tax_core, AnnualTaxCore, AnnualTaxInput};
use crate::types::{AccountBalances, TaxConfig, ZERO_BAL_EPS};

const CONVERSION_SEARCH_TOL: f64 = 1.0;
const CONVERSION_SEARCH_ITERS: usize = 28;
const TAXABLE_SALE_MAX_ITERS: usize = 16;

#[inline]
pub(crate) fn clean_non_neg(v: f64) -> f64 {
    if v.is_finite() {
        v.max(0.0)
    } else {
        0.0
    }
}

pub(crate) struct ConversionYearContext {
    pub age: u16,
    pub partner_age: Option<u16>,
    pub base_ordinary: f64,
    pub base_ltcg: f64,
    pub ss_gross: f64,
    pub lookback_magi: f64,
    pub base_tax: AnnualTaxCore,
    pub rem_buckets: AccountBalances,
    pub gain_share: f64,
    pub bracket_cap_taxable: f64,
    pub pay_tax_from_taxable: bool,
    pub avoid_irmaa_cliff: bool,
}

pub(crate) struct ConversionStepOutput {
    pub roth_conversion: f64,
    pub net_to_roth: f64,
    pub conversion_tax: f64,
    pub sold_taxable: f64,
    pub final_tax: AnnualTaxCore,
    pub post_buckets: AccountBalances,
}

pub(crate) fn execute_year_conversion(
    ctx: &ConversionYearContext,
    cfg: &TaxConfig,
) -> ConversionStepOutput {
    let no_op = ConversionStepOutput {
        roth_conversion: 0.0,
        net_to_roth: 0.0,
        conversion_tax: 0.0,
        sold_taxable: 0.0,
        final_tax: ctx.base_tax,
        post_buckets: ctx.rem_buckets,
    };

    let future_covered = medicare_covered_persons(
        ctx.age + IRMAA_LOOKBACK_YEARS,
        ctx.partner_age.map(|p| p + IRMAA_LOOKBACK_YEARS),
    );
    let irmaa_cap = if cfg.include_irmaa && ctx.avoid_irmaa_cliff && future_covered > 0 {
        safe_irmaa_magi_cap(ctx.base_tax.magi, cfg.filing_status)
    } else {
        None
    };

    let eval_conversion = |gross_conv: f64| -> (AnnualTaxCore, f64, f64) {
        let mut s = 0.0;
        let mut tax_after = compute_annual_tax_core(
            &AnnualTaxInput {
                ordinary_income: ctx.base_ordinary + gross_conv,
                ltcg_income: ctx.base_ltcg,
                ss_gross: ctx.ss_gross,
                other_net_investment_income: 0.0,
                primary_age: ctx.age,
                partner_age: ctx.partner_age,
                irmaa_lookback_magi: Some(ctx.lookback_magi),
                ..AnnualTaxInput::default()
            },
            cfg,
        );
        if ctx.pay_tax_from_taxable && ctx.rem_buckets.taxable > ZERO_BAL_EPS {
            for _ in 0..TAXABLE_SALE_MAX_ITERS {
                let delta_tax = (tax_after.total_tax - ctx.base_tax.total_tax).max(0.0);
                let next_s = delta_tax.min(ctx.rem_buckets.taxable);
                if (next_s - s).abs() <= 0.05 {
                    s = next_s;
                    break;
                }
                s = next_s;
                tax_after = compute_annual_tax_core(
                    &AnnualTaxInput {
                        ordinary_income: ctx.base_ordinary + gross_conv,
                        ltcg_income: ctx.base_ltcg + s * ctx.gain_share,
                        ss_gross: ctx.ss_gross,
                        other_net_investment_income: 0.0,
                        primary_age: ctx.age,
                        partner_age: ctx.partner_age,
                        irmaa_lookback_magi: Some(ctx.lookback_magi),
                        ..AnnualTaxInput::default()
                    },
                    cfg,
                );
            }
        }
        let delta_tax = (tax_after.total_tax - ctx.base_tax.total_tax).max(0.0);
        (tax_after, s, delta_tax)
    };

    let is_feasible = |gross_conv: f64| -> bool {
        let (tax_after, _, _) = eval_conversion(gross_conv);
        if tax_after.taxable_ordinary_income > ctx.bracket_cap_taxable + 1e-6 {
            return false;
        }
        if let Some(cap) = irmaa_cap {
            if tax_after.magi > cap + 1e-6 {
                return false;
            }
        }
        true
    };

    if !is_feasible(0.0) {
        return no_op;
    }

    let max_trad = ctx.rem_buckets.traditional;
    let chosen_conv = if is_feasible(max_trad) {
        max_trad
    } else {
        let (mut lo, mut hi) = (0.0, max_trad);
        for _ in 0..CONVERSION_SEARCH_ITERS {
            if hi - lo <= CONVERSION_SEARCH_TOL {
                break;
            }
            let mid = 0.5 * (lo + hi);
            if is_feasible(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };

    if chosen_conv <= ZERO_BAL_EPS {
        return no_op;
    }

    let (final_tax, sold_taxable, conv_tax) = eval_conversion(chosen_conv);
    let tax_from_taxable = if ctx.pay_tax_from_taxable {
        sold_taxable
    } else {
        0.0
    };
    let withheld_from_ira = (conv_tax - tax_from_taxable).max(0.0).min(chosen_conv);
    let net_to_roth = (chosen_conv - withheld_from_ira).max(0.0);

    ConversionStepOutput {
        roth_conversion: chosen_conv,
        net_to_roth,
        conversion_tax: conv_tax,
        sold_taxable: tax_from_taxable,
        final_tax,
        post_buckets: AccountBalances {
            traditional: (ctx.rem_buckets.traditional - chosen_conv).max(0.0),
            taxable: (ctx.rem_buckets.taxable - tax_from_taxable).max(0.0),
            roth: ctx.rem_buckets.roth + net_to_roth,
        },
    }
}

/// Value ending balances at age 90 on an after-tax basis:
/// - Roth = 100% tax-free.
/// - Taxable = market value minus LTCG + state tax on tracked unrealized capital gains.
/// - Traditional = net of progressive 5-year liquidation federal + state tax.
pub(crate) fn estimate_after_tax_terminal_wealth(
    balances: AccountBalances,
    taxable_basis: f64,
    age: u16,
    partner_age: Option<u16>,
    cfg: &TaxConfig,
) -> f64 {
    let trad = clean_non_neg(balances.traditional);
    let taxable = clean_non_neg(balances.taxable);
    let roth = clean_non_neg(balances.roth);

    let after_tax_trad = if trad <= ZERO_BAL_EPS {
        0.0
    } else {
        let mut liq_cfg = cfg.clone();
        liq_cfg.include_irmaa = false;
        let annual_chunk = trad / 5.0;
        let chunk_tax = compute_annual_tax_core(
            &AnnualTaxInput {
                ordinary_income: annual_chunk,
                ltcg_income: 0.0,
                ss_gross: 0.0,
                other_net_investment_income: 0.0,
                primary_age: age,
                partner_age,
                irmaa_lookback_magi: Some(0.0),
                ..AnnualTaxInput::default()
            },
            &liq_cfg,
        );
        (trad - 5.0 * chunk_tax.total_tax).max(0.0)
    };

    let ltcg_rate = adjusted_ltcg_rate(0.15, cfg);
    let unrealized_gain = (taxable - clean_non_neg(taxable_basis).min(taxable)).max(0.0);
    let taxable_tax = if let Some(state_code) = cfg.state_code {
        let st = crate::tax::state_taxes::compute_state_tax_detailed(
            &crate::tax::state_taxes::StateTaxEvalInput {
                state_code,
                filing_status: cfg.filing_status,
                ordinary_income: 0.0,
                retirement_ordinary_income: 0.0,
                ltcg_income: unrealized_gain,
                ss_gross: 0.0,
                federal_taxable_ss: 0.0,
                federal_agi: unrealized_gain,
                primary_age: age,
                partner_age,
                local_tax_rate: cfg.local_tax_rate,
                next_dollar_is_retirement: Some(true),
            },
        );
        (unrealized_gain * ltcg_rate + st.total_state_and_local_tax).min(unrealized_gain * 0.50)
    } else {
        let state_rate = if cfg.state_tax_rate.is_finite() {
            cfg.state_tax_rate.clamp(0.0, 0.50)
        } else {
            0.0
        };
        let local_rate = clean_non_neg(cfg.local_tax_rate).min(0.20);
        unrealized_gain * (ltcg_rate + state_rate + local_rate).clamp(0.0, 0.50)
    };
    after_tax_trad + (taxable - taxable_tax).max(0.0) + roth
}
