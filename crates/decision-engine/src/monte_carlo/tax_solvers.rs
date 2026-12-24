//! Built-in flat and progressive annual tax solvers for the Monte Carlo simulation loop.

use crate::tax::brackets::{bracket_cap_for_target_rate, standard_deduction};
use crate::tax::rmd_irmaa::{
    compute_rmd, medicare_covered_persons, safe_irmaa_magi_cap, IRMAA_LOOKBACK_YEARS,
};
use crate::tax::solver::{
    compute_annual_tax_core, solve_after_tax_withdrawal_request, AnnualTaxCore, AnnualTaxInput,
    WithdrawalSolveRequest,
};
use crate::types::{
    AccountBalances, AdoptedRothConversionStrategy, FilingStatus, TaxConfig, TaxRegimeMode,
    ZERO_BAL_EPS,
};

use super::types::{AnnualTaxSolver, AnnualTaxYearOutcome, AnnualTaxYearRequest};

/// Draws an after-tax spending need in tax-efficient order matching `monte-carlo-step.ts`:
/// 1. Taxable brokerage (1.0x)
/// 2. Pre-Tax Traditional 401(k)/IRA (grossed up by `1 / (1 - tax_rate)`)
/// 3. Roth / Tax-Free (1.0x)
///
/// Returns `(updated_taxable, updated_pre_tax, updated_roth, gross_pre_tax_drawn, tax_paid)`.
#[must_use]
pub fn apply_after_tax_withdrawal_detailed(
    mut taxable: f64,
    mut pre_tax: f64,
    mut roth: f64,
    need: f64,
    tax_rate: f64,
) -> (f64, f64, f64, f64, f64) {
    let mut rem = need;
    let from_taxable = taxable.min(rem);
    taxable -= from_taxable;
    rem -= from_taxable;

    let mut gross_pre_tax_drawn = 0.0;
    let mut tax_paid = 0.0;

    if rem > 0.0 && pre_tax > 0.0 {
        let net_factor = (1.0 - tax_rate).max(0.05);
        let gross_needed = rem / net_factor;
        let gross_taken = pre_tax.min(gross_needed);
        pre_tax -= gross_taken;
        rem = (rem - gross_taken * net_factor).max(0.0);
        gross_pre_tax_drawn = gross_taken;
        tax_paid = gross_taken * (1.0 - net_factor);
    }

    if rem > 0.0 && roth > 0.0 {
        let from_roth = roth.min(rem);
        roth -= from_roth;
    }

    (taxable, pre_tax, roth, gross_pre_tax_drawn, tax_paid)
}

/// Direct 3-tuple parity wrapper matching TypeScript `applyAfterTaxWithdrawal`.
#[must_use]
pub fn apply_after_tax_withdrawal(
    taxable: f64,
    pre_tax: f64,
    roth: f64,
    need: f64,
    tax_rate: f64,
) -> (f64, f64, f64) {
    let (t, pt, rt, _, _) =
        apply_after_tax_withdrawal_detailed(taxable, pre_tax, roth, need, tax_rate);
    (t, pt, rt)
}

/// Approximate 2026 gross income ceiling (standard deduction + bracket upper bound) for
/// `FlatTaxSolver` Roth conversions so Roth ladders run cleanly even without Wave 1C's
/// full progressive federal tax solver plugged in.
fn approximate_gross_bracket_ceiling(filing: FilingStatus, target_rate_pct: f64) -> f64 {
    match filing {
        FilingStatus::Single => {
            if target_rate_pct <= 10.0 {
                28_500.0
            } else if target_rate_pct <= 12.0 {
                66_500.0
            } else if target_rate_pct <= 22.0 {
                121_800.0
            } else if target_rate_pct <= 24.0 {
                217_875.0
            } else if target_rate_pct <= 32.0 {
                272_325.0
            } else if target_rate_pct <= 35.0 {
                656_700.0
            } else {
                f64::INFINITY
            }
        }
        FilingStatus::Mfj => {
            if target_rate_pct <= 10.0 {
                57_000.0
            } else if target_rate_pct <= 12.0 {
                133_000.0
            } else if target_rate_pct <= 22.0 {
                243_600.0
            } else if target_rate_pct <= 24.0 {
                435_750.0
            } else if target_rate_pct <= 32.0 {
                544_650.0
            } else if target_rate_pct <= 35.0 {
                800_900.0
            } else {
                f64::INFINITY
            }
        }
    }
}

fn irmaa_tier1_cliff(filing: FilingStatus) -> f64 {
    match filing {
        FilingStatus::Single => 109_000.0,
        FilingStatus::Mfj => 218_000.0,
    }
}

/// Built-in zero-dependency flat-rate [`AnnualTaxSolver`].
///
/// Reproduces `personal-finance`'s legacy `Taxable -> Pre-Tax (1/(1-t)) -> Roth` drawdown
/// order bit-for-bit, while also executing adopted Roth conversions when enabled.
#[derive(Debug, Clone, Copy, Default)]
pub struct FlatTaxSolver;

impl AnnualTaxSolver for FlatTaxSolver {
    fn solve_year(&self, req: &AnnualTaxYearRequest<'_>) -> AnnualTaxYearOutcome {
        let mut t = req.balances.taxable.max(0.0);
        let mut pt = req.balances.traditional.max(0.0);
        let mut rt = req.balances.roth.max(0.0);

        let flat_rate = req.tax_config.flat_effective_rate.clamp(0.0, 0.60);
        let mut federal_tax = 0.0;
        let mut gross_income =
            req.social_security_gross + req.ordinary_income_gross + req.tax_free_income;
        let mut trad_drawn = 0.0;

        if req.is_retired {
            let guaranteed = req.social_security_gross
                + req.ordinary_income_gross
                + req.tax_free_income
                + req.life_event_delta;
            let net_draw = req.target_after_tax_spend - guaranteed;
            if net_draw > 0.0 {
                let (nt, npt, nrt, drawn_pt, tax_pt) =
                    apply_after_tax_withdrawal_detailed(t, pt, rt, net_draw, flat_rate);
                t = nt;
                pt = npt;
                rt = nrt;
                trad_drawn = drawn_pt;
                federal_tax += tax_pt;
                gross_income += drawn_pt;
            } else if net_draw < 0.0 {
                t += -net_draw;
            }
        } else if req.target_after_tax_spend > 0.0 {
            let (nt, npt, nrt, drawn_pt, tax_pt) = apply_after_tax_withdrawal_detailed(
                t,
                pt,
                rt,
                req.target_after_tax_spend,
                flat_rate,
            );
            t = nt;
            pt = npt;
            rt = nrt;
            trad_drawn = drawn_pt;
            federal_tax += tax_pt;
            gross_income += drawn_pt;
        }

        let mut roth_converted = 0.0;
        if let Some(rc) = req.roth_conversion {
            if rc.enabled && pt > 0.0 {
                let mut ceiling = approximate_gross_bracket_ceiling(
                    req.tax_config.filing_status,
                    rc.target_bracket_rate_pct,
                );
                if rc.avoid_irmaa_cliff && req.primary_age >= 63 {
                    ceiling = ceiling.min(irmaa_tier1_cliff(req.tax_config.filing_status));
                }
                let used_income =
                    req.ordinary_income_gross + 0.85 * req.social_security_gross + trad_drawn;
                let headroom = (ceiling - used_income).max(0.0);
                let convert_amt = pt.min(headroom);
                if convert_amt > 0.0 {
                    let conv_tax = convert_amt * flat_rate;
                    pt -= convert_amt;
                    if rc.pay_tax_from_taxable {
                        let from_taxable = t.min(conv_tax);
                        t -= from_taxable;
                        let withheld = (conv_tax - from_taxable).max(0.0);
                        rt += (convert_amt - withheld).max(0.0);
                    } else {
                        rt += (convert_amt - conv_tax).max(0.0);
                    }
                    federal_tax += conv_tax;
                    roth_converted = convert_amt;
                    gross_income += convert_amt;
                }
            }
        }

        let marginal_rate = if trad_drawn > 0.0 || roth_converted > 0.0 {
            flat_rate
        } else {
            0.0
        };

        AnnualTaxYearOutcome {
            balances: AccountBalances {
                traditional: pt.max(0.0),
                taxable: t.max(0.0),
                roth: rt.max(0.0),
            },
            federal_tax,
            state_tax: 0.0,
            irmaa: 0.0,
            marginal_rate,
            gross_income,
            magi: req.ordinary_income_gross + trad_drawn + roth_converted,
            rmd_taken: 0.0,
            roth_converted,
            hit_irmaa: false,
        }
    }
}

/// Full-detail progressive U.S. federal + optional state retirement tax [`AnnualTaxSolver`].
///
/// Backed directly by `crate::tax::solver`, `crate::tax::rmd_irmaa`, and `crate::tax::brackets`:
/// - SECURE 2.0 Required Minimum Distributions (age 73/75 via IRS Uniform Lifetime Table)
/// - 2026 progressive federal ordinary brackets + standard deduction (+65+ add-ons)
/// - Long-term capital gains stacking (0%/15%/20%) + 3.8% NIIT
/// - IRC §86 Social Security provisional-income taxation (0%/50%/85%)
/// - Optional flat state income tax with `state_taxes_social_security` toggle
/// - 2026 CMS Part B + Part D Medicare IRMAA tiers with per-path 2-year MAGI lookback
/// - Exact bracket-filling Roth conversions with optional 2-year IRMAA cliff avoidance
///   and iterative taxable-sale LTCG tax funding
#[derive(Debug, Clone, Copy, Default)]
pub struct ProgressiveTaxSolver;

impl AnnualTaxSolver for ProgressiveTaxSolver {
    fn solve_year(&self, req: &AnnualTaxYearRequest<'_>) -> AnnualTaxYearOutcome {
        if req.tax_config.regime_mode == TaxRegimeMode::Flat {
            return FlatTaxSolver.solve_year(req);
        }

        let start_bal = AccountBalances {
            traditional: req.balances.traditional.max(0.0),
            taxable: req.balances.taxable.max(0.0),
            roth: req.balances.roth.max(0.0),
        };
        let gain_share = if req.tax_config.embedded_gain_share.is_finite() {
            req.tax_config.embedded_gain_share.clamp(0.0, 1.0)
        } else {
            0.40
        };

        let rmd_base = if req.prior_year_end_traditional > 0.0 {
            req.prior_year_end_traditional
        } else {
            start_bal.traditional
        };
        let rmd_min = if req.tax_config.include_rmd && rmd_base > ZERO_BAL_EPS {
            compute_rmd(rmd_base, req.primary_age, req.tax_config.primary_birth_year)
        } else {
            0.0
        };

        let fixed_ord = req.ordinary_income_gross.max(0.0);
        let ss_gross = req.social_security_gross.max(0.0);
        let tax_free = req.tax_free_income.max(0.0);

        let (target_net_spend, extra_tax_free_surplus) = if req.is_retired {
            let signed_need = req.target_after_tax_spend - tax_free - req.life_event_delta;
            if signed_need >= 0.0 {
                (signed_need, 0.0)
            } else {
                (0.0, -signed_need)
            }
        } else {
            (req.target_after_tax_spend.max(0.0), 0.0)
        };

        let base_w = solve_after_tax_withdrawal_request(
            &WithdrawalSolveRequest {
                target_net_spend,
                buckets: start_bal,
                embedded_gain_share: gain_share,
                fixed_ordinary_income: fixed_ord,
                non_cash_ordinary_income: 0.0,
                ss_gross,
                rmd_min,
                age: req.primary_age,
                partner_age: req.partner_age,
                irmaa_lookback_magi: req.irmaa_lookback_magi,
            },
            req.tax_config,
        );

        let mut rem_buckets = base_w.ending_buckets;
        rem_buckets.taxable += extra_tax_free_surplus;

        let (roth_converted, final_tax, post_buckets) = match req.roth_conversion {
            Some(rc) if rc.enabled && rem_buckets.traditional > ZERO_BAL_EPS => {
                execute_progressive_roth_conversion(
                    rc,
                    req.primary_age,
                    req.partner_age,
                    fixed_ord + base_w.withdrawn_traditional,
                    base_w.realized_ltcg,
                    ss_gross,
                    req.irmaa_lookback_magi,
                    base_w.tax,
                    rem_buckets,
                    gain_share,
                    req.tax_config,
                )
            }
            _ => (0.0, base_w.tax, rem_buckets),
        };

        AnnualTaxYearOutcome {
            balances: AccountBalances {
                traditional: post_buckets.traditional.max(0.0),
                taxable: post_buckets.taxable.max(0.0),
                roth: post_buckets.roth.max(0.0),
            },
            federal_tax: final_tax.federal_total_tax,
            state_tax: final_tax.state_tax,
            irmaa: final_tax.irmaa_surcharge,
            marginal_rate: final_tax.marginal_ordinary_rate,
            gross_income: final_tax.gross_income,
            magi: final_tax.magi,
            rmd_taken: base_w.rmd_taken,
            roth_converted,
            hit_irmaa: final_tax.irmaa_surcharge > ZERO_BAL_EPS,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_progressive_roth_conversion(
    rc: &AdoptedRothConversionStrategy,
    age: u16,
    partner_age: Option<u16>,
    base_ordinary: f64,
    base_ltcg: f64,
    ss_gross: f64,
    lookback_magi: Option<f64>,
    base_tax: AnnualTaxCore,
    rem_buckets: AccountBalances,
    gain_share: f64,
    cfg: &TaxConfig,
) -> (f64, AnnualTaxCore, AccountBalances) {
    if !rc.enabled || rc.target_bracket_rate_pct <= 0.0 || rem_buckets.traditional <= ZERO_BAL_EPS {
        return (0.0, base_tax, rem_buckets);
    }

    let bracket_cap_taxable =
        bracket_cap_for_target_rate(rc.target_bracket_rate_pct / 100.0, cfg.filing_status);
    let future_covered = medicare_covered_persons(
        age + IRMAA_LOOKBACK_YEARS,
        partner_age.map(|p| p + IRMAA_LOOKBACK_YEARS),
    );
    let irmaa_cap = if cfg.include_irmaa && rc.avoid_irmaa_cliff && future_covered > 0 {
        safe_irmaa_magi_cap(base_tax.magi, cfg.filing_status)
    } else {
        None
    };

    let eval_conversion = |gross_conv: f64| -> (AnnualTaxCore, f64, f64) {
        let mut tax_after = compute_annual_tax_core(
            &AnnualTaxInput {
                ordinary_income: base_ordinary + gross_conv,
                ltcg_income: base_ltcg,
                ss_gross,
                other_net_investment_income: 0.0,
                primary_age: age,
                partner_age,
                irmaa_lookback_magi: lookback_magi,
                retirement_ordinary_income: None,
            },
            cfg,
        );
        let mut s = 0.0;
        if rc.pay_tax_from_taxable && rem_buckets.taxable > ZERO_BAL_EPS {
            if gain_share <= ZERO_BAL_EPS {
                let delta_tax = (tax_after.total_tax - base_tax.total_tax).max(0.0);
                s = delta_tax.min(rem_buckets.taxable);
            } else {
                for _ in 0..16 {
                    let delta_tax = (tax_after.total_tax - base_tax.total_tax).max(0.0);
                    let next_s = delta_tax.min(rem_buckets.taxable);
                    if (next_s - s).abs() <= 0.05 {
                        s = next_s;
                        break;
                    }
                    s = next_s;
                    tax_after = compute_annual_tax_core(
                        &AnnualTaxInput {
                            ordinary_income: base_ordinary + gross_conv,
                            ltcg_income: base_ltcg + s * gain_share,
                            ss_gross,
                            other_net_investment_income: 0.0,
                            primary_age: age,
                            partner_age,
                            irmaa_lookback_magi: lookback_magi,
                            retirement_ordinary_income: None,
                        },
                        cfg,
                    );
                }
            }
        }
        let delta_tax = (tax_after.total_tax - base_tax.total_tax).max(0.0);
        (tax_after, s, delta_tax)
    };

    let is_feasible = |gross_conv: f64| -> bool {
        let (tax_after, _, _) = eval_conversion(gross_conv);
        if tax_after.taxable_ordinary_income > bracket_cap_taxable + 1e-6 {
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
        return (0.0, base_tax, rem_buckets);
    }

    let std_ded = standard_deduction(cfg.filing_status, age, partner_age);
    let mut hi = rem_buckets.traditional;
    if bracket_cap_taxable.is_finite() {
        let ord_upper = (bracket_cap_taxable + std_ded - base_ordinary).max(0.0);
        hi = hi.min(ord_upper);
    }
    if let Some(cap) = irmaa_cap {
        let magi_upper = (cap - base_tax.magi).max(0.0);
        hi = hi.min(magi_upper);
    }
    if hi <= ZERO_BAL_EPS {
        return (0.0, base_tax, rem_buckets);
    }

    let chosen_conv = if is_feasible(hi) {
        hi
    } else {
        let mut lo = 0.0;
        let mut upper = hi;
        for _ in 0..24 {
            if upper - lo <= 1.0 {
                break;
            }
            let mid = 0.5 * (lo + upper);
            if is_feasible(mid) {
                lo = mid;
            } else {
                upper = mid;
            }
        }
        lo
    };

    if chosen_conv <= ZERO_BAL_EPS {
        return (0.0, base_tax, rem_buckets);
    }

    let (final_tax, sold_taxable, conv_tax) = eval_conversion(chosen_conv);
    let tax_from_taxable = if rc.pay_tax_from_taxable {
        sold_taxable
    } else {
        0.0
    };
    let withheld_from_ira = (conv_tax - tax_from_taxable).max(0.0).min(chosen_conv);
    let net_to_roth = (chosen_conv - withheld_from_ira).max(0.0);

    (
        chosen_conv,
        final_tax,
        AccountBalances {
            traditional: (rem_buckets.traditional - chosen_conv).max(0.0),
            taxable: (rem_buckets.taxable - tax_from_taxable).max(0.0),
            roth: rem_buckets.roth + net_to_roth,
        },
    )
}
