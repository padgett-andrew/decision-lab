//! Fast, monotonic, zero-allocation after-tax withdrawal gross-up solver across
//! RMD -> Taxable (realizing LTCG) -> Traditional -> Roth buckets.
//!
//! Uses precomputed per-solve bracket arrays and analytical piecewise-linear Newton steps
//! with safeguarded bracketed fallback (< 10 ms for 100,000 Monte Carlo path-years).

use crate::tax::brackets::{
    ltcg_brackets, niit_threshold, ordinary_brackets, standard_deduction, NIIT_RATE,
};
use crate::tax::rmd_irmaa::{irmaa_tier_for_magi, medicare_covered_persons};
use crate::tax::solver::{AnnualTaxCore, AnnualWithdrawalResult, WithdrawalSolveRequest};
use crate::tax::ss_tax::{ss_thresholds, SS_TIER1_RATE, SS_TIER2_RATE};
use crate::tax::state_taxes::{
    compute_state_tax_detailed_with_schedule, get_state_tax_schedule, StateTaxEvalInput,
    StateTaxSchedule,
};
use crate::types::{AccountBalances, FilingStatus, TaxConfig, TaxRegimeMode, ZERO_BAL_EPS};

const SOLVER_TOL_DOLLARS: f64 = 0.01;
const SOLVER_MAX_ITERS: usize = 24;

#[inline(always)]
fn clean_non_neg(v: f64) -> f64 {
    if v.is_finite() {
        v.max(0.0)
    } else {
        0.0
    }
}

struct FastTaxCtx {
    filing_status: FilingStatus,
    is_flat: bool,
    flat_rate: f64,
    include_niit: bool,
    state_taxes_ss: bool,
    state_schedule: Option<&'static StateTaxSchedule>,
    local_tax_rate: f64,
    primary_age: u16,
    partner_age: Option<u16>,
    ord_uppers: [f64; 7],
    ord_rates: [f64; 7],
    ltcg_uppers: [f64; 3],
    ltcg_rates: [f64; 3],
    std_ded: f64,
    ss_base1: f64,
    ss_base2: f64,
    niit_thresh: f64,
    state_rate: f64,
    covered_persons: u8,
    fixed_irmaa: Option<(f64, u8)>,
    fixed_ord: f64,
    non_cash_ord: f64,
    ss_gross: f64,
    actual_rmd: f64,
    cap_taxable: f64,
    cap_trad_extra: f64,
    cap_roth: f64,
    gain_share: f64,
}

impl FastTaxCtx {
    #[inline]
    fn new(req: &WithdrawalSolveRequest, config: &TaxConfig, start: AccountBalances) -> Self {
        let is_flat = config.regime_mode == TaxRegimeMode::Flat;
        let flat_rate = if config.flat_effective_rate.is_finite() {
            config.flat_effective_rate.clamp(0.0, 0.90)
        } else {
            0.0
        };
        let local_tax_rate = clean_non_neg(config.local_tax_rate).min(0.20);
        let state_rate = if config.state_tax_rate.is_finite() {
            config.state_tax_rate.clamp(0.0, 0.50)
        } else {
            0.0
        };
        let state_schedule = if is_flat {
            None
        } else {
            config.state_code.map(get_state_tax_schedule)
        };
        let mult = if config.tax_hike_multiplier.is_finite() && config.tax_hike_multiplier >= 0.0 {
            config.tax_hike_multiplier
        } else {
            1.0
        };
        let shift = if config.future_tax_rate_shift.is_finite() {
            config.future_tax_rate_shift
        } else {
            0.0
        };

        let ob = ordinary_brackets(config.filing_status);
        let lb = ltcg_brackets(config.filing_status);
        let mut ord_uppers = [0.0; 7];
        let mut ord_rates = [0.0; 7];
        for i in 0..7 {
            ord_uppers[i] = ob[i].upper;
            ord_rates[i] = (ob[i].rate * mult + shift).clamp(0.0, 0.99);
        }
        let ltcg_uppers = [lb[0].upper, lb[1].upper, lb[2].upper];
        let ltcg_rates = [
            0.0,
            (lb[1].rate * mult).clamp(0.0, 0.99),
            (lb[2].rate * mult).clamp(0.0, 0.99),
        ];

        let covered_persons = medicare_covered_persons(req.age, req.partner_age);
        let fixed_irmaa = if !config.include_irmaa || covered_persons == 0 || is_flat {
            Some((0.0, 0))
        } else {
            req.irmaa_lookback_magi.map(|m| {
                let tier = irmaa_tier_for_magi(m, config.filing_status);
                (
                    tier.annual_surcharge_per_person * f64::from(covered_persons),
                    tier.tier_index,
                )
            })
        };
        let (ss_base1, ss_base2) = ss_thresholds(config.filing_status);
        let actual_rmd = clean_non_neg(req.rmd_min).min(start.traditional);
        let gain_share = if req.embedded_gain_share.is_finite() {
            req.embedded_gain_share.clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self {
            filing_status: config.filing_status,
            is_flat,
            flat_rate,
            include_niit: config.include_niit,
            state_taxes_ss: config.state_taxes_social_security,
            state_schedule,
            local_tax_rate,
            primary_age: req.age,
            partner_age: req.partner_age,
            ord_uppers,
            ord_rates,
            ltcg_uppers,
            ltcg_rates,
            std_ded: standard_deduction(config.filing_status, req.age, req.partner_age),
            ss_base1,
            ss_base2,
            niit_thresh: niit_threshold(config.filing_status),
            state_rate,
            covered_persons,
            fixed_irmaa,
            fixed_ord: clean_non_neg(req.fixed_ordinary_income),
            non_cash_ord: clean_non_neg(req.non_cash_ordinary_income),
            ss_gross: clean_non_neg(req.ss_gross),
            actual_rmd,
            cap_taxable: start.taxable,
            cap_trad_extra: (start.traditional - actual_rmd).max(0.0),
            cap_roth: start.roth,
            gain_share,
        }
    }

    #[inline(always)]
    fn eval_ss(&self, other_magi: f64) -> (f64, f64) {
        if self.ss_gross <= 0.0 {
            return (0.0, 0.0);
        }
        let half = 0.5 * self.ss_gross;
        let prov = other_magi + half;
        if prov <= self.ss_base1 {
            return (0.0, 0.0);
        }
        let max_tax = SS_TIER2_RATE * self.ss_gross;
        if prov <= self.ss_base2 {
            let t = (SS_TIER1_RATE * (prov - self.ss_base1)).min(half);
            let m = if t < half - 1e-9 { SS_TIER1_RATE } else { 0.0 };
            (t, m)
        } else {
            let tier1 = (SS_TIER1_RATE * (self.ss_base2 - self.ss_base1)).min(half);
            let t = (tier1 + SS_TIER2_RATE * (prov - self.ss_base2)).min(max_tax);
            let m = if t < max_tax - 1e-9 {
                SS_TIER2_RATE
            } else {
                0.0
            };
            (t, m)
        }
    }

    #[inline(always)]
    fn eval_ordinary(&self, taxable_ord: f64, above_ded: bool) -> (f64, f64, f64) {
        if taxable_ord <= 0.0 {
            return (0.0, 0.0, if above_ded { self.ord_rates[0] } else { 0.0 });
        }
        let mut prev = 0.0;
        let mut tax = 0.0;
        for i in 0..7 {
            let u = self.ord_uppers[i];
            let r = self.ord_rates[i];
            if taxable_ord <= u {
                tax += (taxable_ord - prev) * r;
                let next_r = if taxable_ord < u || i == 6 {
                    r
                } else {
                    self.ord_rates[i + 1]
                };
                return (tax, r, next_r);
            }
            tax += (u - prev) * r;
            prev = u;
        }
        (tax, self.ord_rates[6], self.ord_rates[6])
    }

    #[inline(always)]
    fn eval_ltcg(&self, taxable_ord: f64, taxable_ltcg: f64) -> (f64, f64) {
        if taxable_ltcg <= 0.0 {
            return (0.0, 0.0);
        }
        let end = taxable_ord + taxable_ltcg;
        let t0 = self.ltcg_uppers[0];
        let t1 = self.ltcg_uppers[1];
        let s1 = (end.min(t1).max(t0) - taxable_ord.min(t1).max(t0)).max(0.0);
        let s2 = (end - taxable_ord.max(t1)).max(0.0);
        let tax = s1 * self.ltcg_rates[1] + s2 * self.ltcg_rates[2];
        let next_r = if end < t0 {
            0.0
        } else if end < t1 {
            self.ltcg_rates[1]
        } else {
            self.ltcg_rates[2]
        };
        (tax, next_r)
    }

    #[inline(always)]
    fn eval_state(
        &self,
        ord: f64,
        ltcg: f64,
        taxable_ss: f64,
        magi: f64,
        torpedo: f64,
        strict_above_ded: bool,
    ) -> (f64, f64, f64, f64) {
        if let Some(sched) = self.state_schedule {
            let st = compute_state_tax_detailed_with_schedule(
                sched,
                &StateTaxEvalInput {
                    state_code: sched.code,
                    filing_status: self.filing_status,
                    ordinary_income: ord,
                    retirement_ordinary_income: ord,
                    ltcg_income: ltcg,
                    ss_gross: self.ss_gross,
                    federal_taxable_ss: taxable_ss,
                    federal_agi: magi,
                    primary_age: self.primary_age,
                    partner_age: self.partner_age,
                    local_tax_rate: self.local_tax_rate,
                    next_dollar_is_retirement: Some(true),
                },
            );
            let torpedo_extra = torpedo * (st.ss_marginal_tax_rate + st.agi_phaseout_marginal_rate);
            return (
                st.state_taxable_income,
                st.total_state_and_local_tax,
                st.marginal_ordinary_rate + torpedo_extra,
                st.marginal_ltcg_rate + torpedo_extra,
            );
        }
        let other_magi = ord + ltcg;
        let state_gross = other_magi + if self.state_taxes_ss { taxable_ss } else { 0.0 };
        let state_taxable = (state_gross - self.std_ded).max(0.0);
        let combined_rate = self.state_rate + self.local_tax_rate;
        let state_tax = state_taxable * combined_rate;
        let above = if strict_above_ded {
            state_gross > self.std_ded
        } else {
            state_gross >= self.std_ded
        };
        let st_m = if above {
            combined_rate
                * if self.state_taxes_ss {
                    1.0 + torpedo
                } else {
                    1.0
                }
        } else {
            0.0
        };
        (state_taxable, state_tax, st_m, st_m)
    }

    #[inline(always)]
    fn eval_net_and_slope(&self, x: f64, in_trad_phase: bool) -> (f64, f64) {
        let w_tax = x.min(self.cap_taxable);
        let rem1 = (x - w_tax).max(0.0);
        let w_trad_extra = rem1.min(self.cap_trad_extra);
        let w_roth = (rem1 - w_trad_extra).max(0.0).min(self.cap_roth);
        let w_trad = self.actual_rmd + w_trad_extra;
        let ord = self.fixed_ord + self.non_cash_ord + w_trad;
        let ltcg = w_tax * self.gain_share;
        let cash_in = self.fixed_ord + self.ss_gross + w_trad + w_tax + w_roth;

        if self.is_flat {
            let slope = if in_trad_phase {
                (1.0 - self.flat_rate).max(0.05)
            } else {
                1.0
            };
            return (cash_in - ord * self.flat_rate, slope);
        }

        let other_magi = ord + ltcg;
        let (taxable_ss, torpedo) = self.eval_ss(other_magi);
        let magi = other_magi + taxable_ss;
        let gross_ord = ord + taxable_ss;
        let taxable_ord = (gross_ord - self.std_ded).max(0.0);
        let unused_ded = (self.std_ded - gross_ord).max(0.0);
        let taxable_ltcg = (ltcg - unused_ded).max(0.0);

        let (fed_ord, _, next_ord) = self.eval_ordinary(taxable_ord, gross_ord >= self.std_ded);
        let (fed_ltcg, next_ltcg) = self.eval_ltcg(taxable_ord, taxable_ltcg);
        let niit = if self.include_niit && ltcg > 0.0 {
            NIIT_RATE * ltcg.min((magi - self.niit_thresh).max(0.0))
        } else {
            0.0
        };
        let (_, state_tax, st_marg_ord, st_marg_ltcg) =
            self.eval_state(ord, ltcg, taxable_ss, magi, torpedo, false);
        let irmaa = match self.fixed_irmaa {
            Some((s, _)) => s,
            None => {
                irmaa_tier_for_magi(magi, self.filing_status).annual_surcharge_per_person
                    * f64::from(self.covered_persons)
            }
        };

        let d_tax = if in_trad_phase {
            let niit_d = if self.include_niit
                && ltcg > 0.0
                && magi > self.niit_thresh
                && (magi - self.niit_thresh) < ltcg
            {
                NIIT_RATE * (1.0 + torpedo)
            } else {
                0.0
            };
            next_ord * (1.0 + torpedo) + st_marg_ord + niit_d
        } else if self.gain_share > 0.0 {
            let ltcg_d = if ltcg > unused_ded { next_ltcg } else { 0.0 };
            let niit_d = if self.include_niit && magi > self.niit_thresh {
                NIIT_RATE
            } else {
                0.0
            };
            self.gain_share * (ltcg_d + torpedo * next_ord + niit_d + st_marg_ltcg)
        } else {
            0.0
        };
        (
            cash_in - (fed_ord + fed_ltcg + niit + state_tax + irmaa),
            (1.0 - d_tax).max(0.05),
        )
    }

    #[inline]
    fn finalize(&self, start: AccountBalances, target: f64, x: f64) -> AnnualWithdrawalResult {
        let w_tax = x.min(self.cap_taxable);
        let rem1 = (x - w_tax).max(0.0);
        let w_trad_extra = rem1.min(self.cap_trad_extra);
        let w_roth = (rem1 - w_trad_extra).max(0.0).min(self.cap_roth);
        let w_trad = self.actual_rmd + w_trad_extra;
        let ord = self.fixed_ord + self.non_cash_ord + w_trad;
        let ltcg = w_tax * self.gain_share;
        let gross_income = ord + ltcg + self.ss_gross;

        let tax = if self.is_flat {
            let fed_ord = ord * self.flat_rate;
            AnnualTaxCore {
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
                marginal_ordinary_rate: self.flat_rate,
                effective_marginal_rate: self.flat_rate,
                effective_tax_rate: if gross_income > ZERO_BAL_EPS {
                    fed_ord / gross_income
                } else {
                    0.0
                },
            }
        } else {
            let other_magi = ord + ltcg;
            let (taxable_ss, torpedo) = self.eval_ss(other_magi);
            let magi = other_magi + taxable_ss;
            let gross_ord = ord + taxable_ss;
            let taxable_ord = (gross_ord - self.std_ded).max(0.0);
            let unused_ded = (self.std_ded - gross_ord).max(0.0);
            let taxable_ltcg = (ltcg - unused_ded).max(0.0);
            let (fed_ord, marg_ord, next_ord) =
                self.eval_ordinary(taxable_ord, gross_ord + (1.0 + torpedo) > self.std_ded);
            let (fed_ltcg, _) = self.eval_ltcg(taxable_ord, taxable_ltcg);
            let niit = if self.include_niit && ltcg > 0.0 {
                NIIT_RATE * ltcg.min((magi - self.niit_thresh).max(0.0))
            } else {
                0.0
            };
            let fed_total = fed_ord + fed_ltcg + niit;
            let (state_taxable, state_tax, st_m, _) =
                self.eval_state(ord, ltcg, taxable_ss, magi, torpedo, true);
            let (irmaa, irmaa_tier) = match self.fixed_irmaa {
                Some(pair) => pair,
                None => {
                    let t = irmaa_tier_for_magi(magi, self.filing_status);
                    (
                        t.annual_surcharge_per_person * f64::from(self.covered_persons),
                        t.tier_index,
                    )
                }
            };
            let total_tax = fed_total + state_tax + irmaa;
            AnnualTaxCore {
                gross_income,
                magi,
                standard_deduction: self.std_ded,
                taxable_ss,
                taxable_ss_fraction: if self.ss_gross > 0.0 {
                    taxable_ss / self.ss_gross
                } else {
                    0.0
                },
                ss_torpedo_inclusion: torpedo,
                taxable_ordinary_income: taxable_ord,
                taxable_ltcg_income: taxable_ltcg,
                total_taxable_income: taxable_ord + taxable_ltcg,
                federal_ordinary_tax: fed_ord,
                federal_ltcg_tax: fed_ltcg,
                niit_tax: niit,
                federal_total_tax: fed_total,
                state_taxable_income: state_taxable,
                state_tax,
                irmaa_surcharge: irmaa,
                irmaa_tier,
                total_tax,
                marginal_ordinary_rate: marg_ord,
                effective_marginal_rate: (next_ord * (1.0 + torpedo) + st_m).clamp(0.0, 0.99),
                effective_tax_rate: if gross_income > ZERO_BAL_EPS {
                    total_tax / gross_income
                } else {
                    0.0
                },
            }
        };

        let net_cash = self.fixed_ord + self.ss_gross + w_trad + w_tax + w_roth - tax.total_tax;
        let surplus_cash = (net_cash - target).max(0.0);
        let shortfall = (target - net_cash).max(0.0);
        AnnualWithdrawalResult {
            rmd_taken: self.actual_rmd,
            withdrawn_traditional: w_trad,
            withdrawn_taxable: w_tax,
            withdrawn_roth: w_roth,
            total_gross_withdrawal: w_trad + w_tax + w_roth,
            realized_ltcg: ltcg,
            net_cash_delivered: (target - shortfall).max(0.0).min(net_cash.max(0.0)),
            surplus_cash,
            shortfall,
            ending_buckets: AccountBalances {
                traditional: (start.traditional - w_trad).max(0.0),
                taxable: (start.taxable - w_tax).max(0.0) + surplus_cash,
                roth: (start.roth - w_roth).max(0.0),
            },
            tax,
        }
    }
}

/// Fast, monotonic, zero-allocation after-tax withdrawal solver.
///
/// Draws mandatory `rmd_min` from Traditional first, then Taxable brokerage (realizing
/// `embedded_gain_share` LTCG), then remaining Traditional IRA, then tax-free Roth.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn solve_after_tax_withdrawal(
    target_net_spend: f64,
    buckets: AccountBalances,
    embedded_gain_share: f64,
    fixed_ordinary_income: f64,
    ss_gross: f64,
    rmd_min: f64,
    age: u16,
    partner_age: Option<u16>,
    config: &TaxConfig,
) -> AnnualWithdrawalResult {
    solve_after_tax_withdrawal_request(
        &WithdrawalSolveRequest {
            target_net_spend,
            buckets,
            embedded_gain_share,
            fixed_ordinary_income,
            non_cash_ordinary_income: 0.0,
            ss_gross,
            rmd_min,
            age,
            partner_age,
            irmaa_lookback_magi: None,
        },
        config,
    )
}

/// Struct-based after-tax withdrawal solver supporting 2-year IRMAA lookback and
/// simultaneous non-cash ordinary income (e.g. Roth conversions).
#[must_use]
#[inline]
pub fn solve_after_tax_withdrawal_request(
    req: &WithdrawalSolveRequest,
    config: &TaxConfig,
) -> AnnualWithdrawalResult {
    let target = clean_non_neg(req.target_net_spend);
    let start = AccountBalances {
        traditional: clean_non_neg(req.buckets.traditional),
        taxable: clean_non_neg(req.buckets.taxable),
        roth: clean_non_neg(req.buckets.roth),
    };
    let ctx = FastTaxCtx::new(req, config, start);
    let x1 = ctx.cap_taxable;
    let x2 = x1 + ctx.cap_trad_extra;
    let x3 = x2 + ctx.cap_roth;

    let (net0, slope0) = ctx.eval_net_and_slope(0.0, x1 <= ZERO_BAL_EPS);
    if net0 >= target - SOLVER_TOL_DOLLARS || x3 <= ZERO_BAL_EPS {
        return ctx.finalize(start, target, 0.0);
    }

    let (mut cur_x, mut cur_net, mut cur_slope) = (0.0, net0, slope0);
    if ctx.cap_taxable > ZERO_BAL_EPS {
        if let Some(x_sol) = solve_phase_newton(&ctx, cur_x, cur_net, cur_slope, x1, target, false)
        {
            return ctx.finalize(start, target, x_sol);
        }
        let (n1, s1) = ctx.eval_net_and_slope(x1, true);
        if n1 >= target - SOLVER_TOL_DOLLARS {
            return ctx.finalize(start, target, x1);
        }
        cur_x = x1;
        cur_net = n1;
        cur_slope = s1;
    }

    if ctx.cap_trad_extra > ZERO_BAL_EPS {
        if let Some(x_sol) = solve_phase_newton(&ctx, cur_x, cur_net, cur_slope, x2, target, true) {
            return ctx.finalize(start, target, x_sol);
        }
        let (n2, _) = ctx.eval_net_and_slope(x2, true);
        if n2 >= target - SOLVER_TOL_DOLLARS {
            return ctx.finalize(start, target, x2);
        }
        cur_x = x2;
        cur_net = n2;
    }

    let roth_needed = (target - cur_net).max(0.0).min(ctx.cap_roth);
    ctx.finalize(start, target, cur_x + roth_needed)
}

#[inline(always)]
fn solve_phase_newton(
    ctx: &FastTaxCtx,
    lo_in: f64,
    net_lo_in: f64,
    slope_lo_in: f64,
    phase_hi: f64,
    target: f64,
    in_trad: bool,
) -> Option<f64> {
    let mut lo = lo_in;
    let mut hi: Option<f64> = None;
    let mut x = (lo + (target - net_lo_in) / slope_lo_in).clamp(lo, phase_hi);

    for _ in 0..SOLVER_MAX_ITERS {
        let (net, slope) = ctx.eval_net_and_slope(x, in_trad);
        let diff = net - target;
        if diff.abs() <= SOLVER_TOL_DOLLARS {
            return Some(x);
        }
        if diff > 0.0 {
            hi = Some(x);
        } else {
            if (phase_hi - x) <= SOLVER_TOL_DOLLARS {
                return None;
            }
            lo = x;
        }
        let newton = x - diff / slope;
        x = match hi {
            Some(h) => {
                if (h - lo) <= SOLVER_TOL_DOLLARS {
                    return Some(h);
                }
                let margin = 0.02 * (h - lo);
                if newton > lo + margin && newton < h - margin {
                    newton
                } else {
                    0.5 * (lo + h)
                }
            }
            None => {
                if newton >= phase_hi {
                    phase_hi
                } else if newton <= lo + SOLVER_TOL_DOLLARS {
                    0.5 * (lo + phase_hi)
                } else {
                    newton
                }
            }
        };
    }
    hi
}
