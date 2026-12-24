//! Zero-allocation after-tax withdrawal waterfall solver (`Taxable -> Traditional -> Roth`).

use crate::tax::solver_types::{AnnualWithdrawalResult, WithdrawalSolveRequest};
use crate::tax::withdrawal_ctx::{clean_non_neg, FastTaxCtx, SOLVER_MAX_ITERS, SOLVER_TOL_DOLLARS};
use crate::types::{AccountBalances, TaxConfig, ZERO_BAL_EPS};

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
