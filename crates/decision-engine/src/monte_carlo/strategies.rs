//! Native strategy execution helpers for Monte Carlo:
//! - [`FlatTaxSolver`] & [`apply_after_tax_withdrawal`] (legacy flat-rate tax & Roth conversion hook)
//! - Social Security claiming factors, spousal top-up, and survivor step-up rules
//! - [`DefaultSpiaPricer`] (backed by `crate::mortality` SOA 2012 IAM Basic single & J&S curves)
//!   and multi-bucket SPIA funding waterfall (`Optimal`, `TradFirst`, `TaxableFirst`).

use crate::mortality::{
    joint_annuity_pv_factor, joint_survival_curve, single_annuity_pv_factor, survival_curve,
    MAX_PERIOD_CERTAIN, MAX_PURCHASE_AGE, MIN_TABLE_AGE,
};
use crate::tax::brackets::{bracket_cap_for_target_rate, standard_deduction};
use crate::tax::rmd_irmaa::{
    compute_rmd, medicare_covered_persons, safe_irmaa_magi_cap, IRMAA_LOOKBACK_YEARS,
};
use crate::tax::solver::{
    compute_annual_tax_core, solve_after_tax_withdrawal_request, AnnualTaxCore, AnnualTaxInput,
    WithdrawalSolveRequest,
};
use crate::types::{
    AccountBalances, AdoptedRothConversionStrategy, AdoptedSocialSecurityStrategy,
    AdoptedSpiaStrategy, ColaMode, FilingStatus, FundingOrder, MortalityBasis,
    SurvivorReductionRule, TaxConfig, TaxRegimeMode, FIXED_COLA_3PCT, ZERO_BAL_EPS,
};

use super::types::{
    AnnualTaxSolver, AnnualTaxYearOutcome, AnnualTaxYearRequest, SpiaPayoutPricer, SpiaQuote,
    SpiaQuoteRequest,
};

/// Default risk-free TIPS real interest rate used by [`DefaultSpiaPricer`] (2.0%).
pub const DEFAULT_SPIA_REAL_RATE: f64 = 0.02;
/// Default expected inflation rate used by [`DefaultSpiaPricer`] (2.25%).
pub const DEFAULT_SPIA_INFLATION_RATE: f64 = 0.0225;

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

// ---------------------------------------------------------------------------
// Social Security Claiming, Spousal Top-Up, and Survivor Step-Up Rules
// ---------------------------------------------------------------------------

/// Statutory SSA own-benefit claiming multiplier relative to FRA 67 (`62..=70`).
///
/// - Early claiming before 67: `-5/9%` per month for the first 36 months (`-20%`),
///   `-5/12%` per month beyond 36 months (`0.70` at age 62).
/// - Delayed retirement credits after 67: `+2/3%` per month (`+8%/yr`, `1.24` at age 70).
#[must_use]
pub fn ss_claim_factor(claim_age: u16) -> f64 {
    let age = claim_age.clamp(62, 70);
    if age < 67 {
        let months_early = u32::from(67 - age) * 12;
        let first_36 = f64::from(months_early.min(36));
        let extra = f64::from(months_early.saturating_sub(36));
        1.0 - first_36 * (5.0 / 900.0) - extra * (5.0 / 1200.0)
    } else if age == 67 {
        1.0
    } else {
        let months_delayed = u32::from(age - 67) * 12;
        1.0 + f64::from(months_delayed) * (2.0 / 300.0)
    }
}

/// Statutory SSA spousal top-up early claiming reduction multiplier relative to FRA 67.
///
/// - Before 67: `-25/36%` per month for the first 36 months (`-25%`),
///   `-5/12%` per month beyond 36 months (`0.65` at age 62).
/// - No delayed retirement credits past FRA 67 (`1.0` at 67+).
#[must_use]
pub fn ss_spousal_reduction_factor(claim_age: u16) -> f64 {
    let age = claim_age.clamp(62, 70);
    if age >= 67 {
        return 1.0;
    }
    let months_early = u32::from(67 - age) * 12;
    let first_36 = f64::from(months_early.min(36));
    let extra = f64::from(months_early.saturating_sub(36));
    1.0 - first_36 * (25.0 / 3600.0) - extra * (5.0 / 1200.0)
}

/// Resolved annual Social Security benefit evaluator handling both legacy baseline
/// inputs and native `AdoptedSocialSecurityStrategy` overlays.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ResolvedSocialSecurity {
    Baseline {
        primary_annual: f64,
        primary_start_age: i32,
        partner_annual: f64,
        partner_start_age: i32,
        partner_age_diff: i32,
    },
    Adopted {
        primary_pia_annual: f64,
        primary_own_annual: f64,
        primary_claim_age: i32,
        partner: Option<AdoptedPartnerSs>,
        partner_age_diff: i32,
        end_age: i32,
    },
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct AdoptedPartnerSs {
    pub pia_annual: f64,
    pub own_annual: f64,
    pub claim_age: i32,
}

impl ResolvedSocialSecurity {
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn resolve(
        baseline_primary_monthly: f64,
        baseline_primary_start: i32,
        baseline_partner_monthly: f64,
        baseline_partner_start: i32,
        partner_age_diff: i32,
        end_age: i32,
        adopted: Option<&AdoptedSocialSecurityStrategy>,
    ) -> Self {
        if let Some(ss) = adopted.filter(|s| s.enabled) {
            let p_claim = ss.primary_claim_age.clamp(62, 70);
            let p_pia_annual = ss.primary_pia_monthly.max(0.0) * 12.0;
            let p_own_annual = p_pia_annual * ss_claim_factor(p_claim);
            let partner = ss.partner_claim_age.map(|s_claim_raw| {
                let s_claim = s_claim_raw.clamp(62, 70);
                let s_pia_annual = ss.partner_pia_monthly.max(0.0) * 12.0;
                AdoptedPartnerSs {
                    pia_annual: s_pia_annual,
                    own_annual: s_pia_annual * ss_claim_factor(s_claim),
                    claim_age: i32::from(s_claim),
                }
            });
            Self::Adopted {
                primary_pia_annual: p_pia_annual,
                primary_own_annual: p_own_annual,
                primary_claim_age: i32::from(p_claim),
                partner,
                partner_age_diff,
                end_age,
            }
        } else {
            Self::Baseline {
                primary_annual: baseline_primary_monthly.max(0.0) * 12.0,
                primary_start_age: baseline_primary_start,
                partner_annual: baseline_partner_monthly.max(0.0) * 12.0,
                partner_start_age: baseline_partner_start,
                partner_age_diff,
            }
        }
    }

    /// Full steady-state annual household Social Security benefit once all claiming ages are reached.
    #[must_use]
    pub fn full_annual_benefit(&self) -> f64 {
        match *self {
            Self::Baseline {
                primary_annual,
                partner_annual,
                ..
            } => primary_annual + partner_annual,
            Self::Adopted {
                primary_pia_annual,
                primary_own_annual,
                primary_claim_age,
                partner,
                ..
            } => {
                if let Some(p) = partner {
                    let p_top_up = (0.5 * p.pia_annual - primary_pia_annual).max(0.0)
                        * ss_spousal_reduction_factor(primary_claim_age as u16);
                    let s_top_up = (0.5 * primary_pia_annual - p.pia_annual).max(0.0)
                        * ss_spousal_reduction_factor(p.claim_age as u16);
                    primary_own_annual + p.own_annual + p_top_up + s_top_up
                } else {
                    primary_own_annual
                }
            }
        }
    }

    /// Gross annual Social Security benefit received at primary's `age`.
    #[must_use]
    pub fn annual_benefit_at_age(&self, age: i32) -> f64 {
        match *self {
            Self::Baseline {
                primary_annual,
                primary_start_age,
                partner_annual,
                partner_start_age,
                partner_age_diff,
            } => {
                let p_ben = if age >= primary_start_age {
                    primary_annual
                } else {
                    0.0
                };
                let s_ben = if age + partner_age_diff >= partner_start_age {
                    partner_annual
                } else {
                    0.0
                };
                p_ben + s_ben
            }
            Self::Adopted {
                primary_pia_annual,
                primary_own_annual,
                primary_claim_age,
                partner,
                partner_age_diff,
                end_age,
            } => {
                let Some(p) = partner else {
                    return if age >= primary_claim_age {
                        primary_own_annual
                    } else {
                        0.0
                    };
                };

                let s_age = age + partner_age_diff;
                // Survivor step-up rule: if older partner has exceeded the planning horizon
                // (`s_age > end_age`) while primary remains alive (`age <= end_age`),
                // surviving primary receives the higher of the two claimed benefits.
                if s_age > end_age && age <= end_age {
                    return if age >= primary_claim_age.min(60) {
                        primary_own_annual.max(p.own_annual)
                    } else {
                        0.0
                    };
                }

                let p_active = age >= primary_claim_age;
                let s_active = s_age >= p.claim_age;
                let mut total = 0.0;
                if p_active {
                    total += primary_own_annual;
                }
                if s_active {
                    total += p.own_annual;
                }
                if p_active && s_active {
                    let p_top_up = (0.5 * p.pia_annual - primary_pia_annual).max(0.0)
                        * ss_spousal_reduction_factor(primary_claim_age as u16);
                    let s_top_up = (0.5 * primary_pia_annual - p.pia_annual).max(0.0)
                        * ss_spousal_reduction_factor(p.claim_age as u16);
                    total += p_top_up + s_top_up;
                }
                total
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SPIA Pricer & Multi-Bucket Funding Execution
// ---------------------------------------------------------------------------

/// Default actuarial SPIA pricer backed directly by `crate::mortality`
/// (SOA 2012 IAM Basic single-life and Joint-and-Survivor annuity PV factors).
#[derive(Debug, Clone, Copy)]
pub struct DefaultSpiaPricer {
    pub real_rate: f64,
    pub inflation_rate: f64,
}

impl Default for DefaultSpiaPricer {
    fn default() -> Self {
        Self {
            real_rate: DEFAULT_SPIA_REAL_RATE,
            inflation_rate: DEFAULT_SPIA_INFLATION_RATE,
        }
    }
}

impl SpiaPayoutPricer for DefaultSpiaPricer {
    fn quote(&self, req: &SpiaQuoteRequest) -> SpiaQuote {
        let p_age = req.purchase_age.clamp(MIN_TABLE_AGE, MAX_PURCHASE_AGE);
        let pc = req.period_certain_years.min(MAX_PERIOD_CERTAIN);
        let load = req.insurer_load.clamp(0.0, 0.25);

        let (pv_ann, life_exp_ann) = match req.partner_purchase_age {
            Some(s_age_raw) if req.survivor_pct > 0.0 => {
                let s_age = s_age_raw.clamp(MIN_TABLE_AGE, MAX_PURCHASE_AGE);
                let surv_pct = req.survivor_pct.clamp(0.0, 1.0);
                let joint = joint_survival_curve(
                    p_age,
                    req.primary_sex,
                    1.0,
                    s_age,
                    req.partner_sex,
                    1.0,
                    MortalityBasis::Annuitant,
                )
                .expect("clamped purchase ages and unit health always build valid joint curve");
                let pv = joint_annuity_pv_factor(
                    &joint,
                    surv_pct,
                    SurvivorReductionRule::EitherDeath,
                    self.real_rate,
                    self.inflation_rate,
                    req.cola_mode,
                    pc,
                )
                .expect("clamped SPIA pricing parameters always produce valid joint PV factor");
                (pv, joint.last_survivor_life_expectancy)
            }
            _ => {
                let curve = survival_curve(p_age, req.primary_sex, MortalityBasis::Annuitant, 1.0)
                    .expect("clamped purchase age and unit health always build valid curve");
                let pv = single_annuity_pv_factor(
                    &curve,
                    self.real_rate,
                    self.inflation_rate,
                    req.cola_mode,
                    pc,
                )
                .expect("clamped SPIA pricing parameters always produce valid single PV factor");
                (pv, curve.life_expectancy)
            }
        };

        let market_payout_rate = if pv_ann > 0.0 {
            (1.0 - load) / pv_ann
        } else {
            0.0
        };
        let expected_return_mult = (market_payout_rate * life_exp_ann).max(1.0);
        let exclusion_ratio = (1.0 / expected_return_mult).min(1.0);
        let basis_recovery_years = life_exp_ann.round().max(1.0) as u16;

        SpiaQuote {
            market_payout_rate,
            exclusion_ratio,
            basis_recovery_years,
        }
    }
}

/// Statutory federal LTCG rate mapped from marginal ordinary rate (matching `spia_annuities/tax.py`).
#[must_use]
pub fn ltcg_rate_for_marginal(marginal_rate: f64) -> f64 {
    if marginal_rate <= 0.12 {
        0.0
    } else if marginal_rate <= 0.32 {
        0.15
    } else {
        0.20
    }
}

/// Per-path state of an active SPIA contract after purchase executes in Monte Carlo.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ActiveSpiaContract {
    pub purchased: bool,
    pub trad_initial_income: f64,
    pub taxable_initial_income: f64,
    pub roth_initial_income: f64,
    pub real_factor: f64,
    pub years_paid: u16,
    pub premium_paid: f64,
    pub funded_traditional: f64,
    pub funded_taxable: f64,
    pub funded_roth: f64,
    pub upfront_fed_tax: f64,
    pub upfront_state_tax: f64,
}

impl ActiveSpiaContract {
    /// Executes a SPIA purchase on `balances` according to `spia.funding_order`,
    /// deducting gross funding from buckets and upfront LTCG tax on Taxable funding.
    pub fn execute_purchase(
        balances: &mut AccountBalances,
        spia: &AdoptedSpiaStrategy,
        quote: SpiaQuote,
        embedded_gain_share: f64,
        federal_ltcg_rate: f64,
        state_tax_rate: f64,
    ) -> Self {
        let total = balances.total().max(0.0);
        let share = spia.annuity_share.clamp(0.0, 1.0);
        let target_gross = total * share;
        if target_gross <= 0.0 || quote.market_payout_rate <= 0.0 {
            return Self::default();
        }

        let mut rem = target_gross;
        let (funded_traditional, funded_taxable, funded_roth) = match spia.funding_order {
            FundingOrder::Optimal | FundingOrder::TradFirst => {
                let a_tr = rem.min(balances.traditional);
                rem = (rem - a_tr).max(0.0);
                let a_tx = rem.min(balances.taxable);
                rem = (rem - a_tx).max(0.0);
                let a_ro = rem.min(balances.roth);
                (a_tr, a_tx, a_ro)
            }
            FundingOrder::TaxableFirst => {
                let a_tx = rem.min(balances.taxable);
                rem = (rem - a_tx).max(0.0);
                let a_tr = rem.min(balances.traditional);
                rem = (rem - a_tr).max(0.0);
                let a_ro = rem.min(balances.roth);
                (a_tr, a_tx, a_ro)
            }
        };

        balances.traditional = (balances.traditional - funded_traditional).max(0.0);
        balances.taxable = (balances.taxable - funded_taxable).max(0.0);
        balances.roth = (balances.roth - funded_roth).max(0.0);

        let gain_share = embedded_gain_share.clamp(0.0, 1.0);
        let realized_gain = funded_taxable * gain_share;
        let upfront_fed_tax = realized_gain * federal_ltcg_rate.clamp(0.0, 0.30);
        let upfront_state_tax = realized_gain * state_tax_rate.clamp(0.0, 0.20);
        let total_upfront_tax = (upfront_fed_tax + upfront_state_tax).min(funded_taxable);

        let net_taxable_premium = (funded_taxable - total_upfront_tax).max(0.0);
        let premium_paid = funded_traditional + net_taxable_premium + funded_roth;

        Self {
            purchased: true,
            trad_initial_income: funded_traditional * quote.market_payout_rate,
            taxable_initial_income: net_taxable_premium * quote.market_payout_rate,
            roth_initial_income: funded_roth * quote.market_payout_rate,
            real_factor: 1.0,
            years_paid: 0,
            premium_paid,
            funded_traditional,
            funded_taxable,
            funded_roth,
            upfront_fed_tax,
            upfront_state_tax,
        }
    }

    /// Advances real purchasing power for the current year and returns
    /// `(ordinary_taxable_income, tax_free_income)` in today's real dollars.
    pub fn step_income(
        &mut self,
        cola_mode: ColaMode,
        annual_inflation: f64,
        quote: SpiaQuote,
        survivor_multiplier: f64,
    ) -> (f64, f64) {
        if !self.purchased {
            return (0.0, 0.0);
        }
        if self.years_paid > 0 {
            let denom = (1.0 + annual_inflation).max(0.1);
            match cola_mode {
                ColaMode::RealCpi => {}
                ColaMode::Nominal => {
                    self.real_factor /= denom;
                }
                ColaMode::Fixed3Pct => {
                    self.real_factor *= (1.0 + FIXED_COLA_3PCT) / denom;
                }
            }
        }

        let mult = self.real_factor * survivor_multiplier.clamp(0.0, 1.0);
        let trad_inc = self.trad_initial_income * mult;
        let tx_inc = self.taxable_initial_income * mult;
        let roth_inc = self.roth_initial_income * mult;

        let (tx_ord, tx_free) = if self.years_paid < quote.basis_recovery_years {
            let free = tx_inc * quote.exclusion_ratio;
            (tx_inc - free, free)
        } else {
            (tx_inc, 0.0)
        };

        self.years_paid = self.years_paid.saturating_add(1);
        (trad_inc + tx_ord, roth_inc + tx_free)
    }
}
