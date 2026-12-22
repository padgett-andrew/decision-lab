//! Pure Yaari-Merton Euler drawdown, sequential 3-bucket optimization, and exact after-tax AEW.
//! Mirrors Python `spia_annuities/lifecycle.py` and `apadgett-com/src/scripts/spia-lab/lifecycle.ts`.

use serde::{Deserialize, Serialize};

use crate::error::EngineError;
use crate::mortality::default_mortality_anchors;
use crate::spia::pricing::{
    price_spia_with_anchors, remaining_guarantee_pvs, SpiaParams, SpiaPricing,
};
use crate::spia::tax_location::{
    build_funding_split_with_order, liquid_profile_for_balances, AnnuityFundingSplit,
    LiquidBucketProfile, HALF_YEAR,
};
use crate::spia::utility::{
    build_euler_vectors, build_lifecycle_context, score_lifecycle_path, EulerVectors,
    LifecycleContext, PathResult, PathScoreInput, EULER_ZERO_EPS, SUBSISTENCE_MIN,
    SUBSISTENCE_SS_SHARE,
};
use crate::types::{AccountBalances, FundingOrder, MortalityAnchors};

pub const INFL_REGIME_WEIGHTS: [f64; 3] = [0.25, 0.50, 0.25];
pub const ALPHA_COARSE_STEPS: usize = 20;
pub const ALPHA_FINE_STEPS: usize = 10;
pub const RESERVE_GRID_STEPS: usize = 5;
pub const BISECT_ITERS: usize = 24;
pub const AEW_BISECT_ITERS: usize = 16;
pub const AEW_MAX_FACTOR: f64 = 3.5;
pub const AEW_UPPER_CAP: f64 = 10.0;
pub const AEW_LOWER_FLOOR: f64 = 0.005;
pub const ZERO_WEALTH_EPS: f64 = 1e-6;
pub const UTILITY_TOL: f64 = 1e-11;
pub const AGE_85: u16 = 85;
pub const MAX_BISECT_HI: f64 = 1e12;
pub const RETURN_EQ_EPS: f64 = 1e-12;
pub const MIN_RECOMMENDED_AEW: f64 = 1.004;
pub const MIN_RECOMMENDED_SHARE: f64 = 0.045;
pub const MIN_INTERACTIVE_WEALTH: f64 = 10_000.0;

/// Complete 20-field optimal annuitization result (16 bundle fields + 4 WASM fields per `#5`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct OptimalResult {
    pub optimal_annuity_share: f64,
    pub optimal_reserve_share: f64,
    pub optimal_drawdown_share: f64,
    pub base_reserve_share: f64,
    pub annuity_traditional_dollars: f64,
    pub annuity_taxable_dollars: f64,
    pub annuity_roth_dollars: f64,
    pub liquid_traditional_dollars: f64,
    pub liquid_taxable_dollars: f64,
    pub liquid_roth_dollars: f64,
    pub effective_after_tax_mwr: f64,
    pub liquid_equity_weight: f64,
    pub liquid_ce_real_return: f64,
    pub upfront_tax_cost_dollars: f64,
    pub initial_after_tax_spia_income: f64,
    pub initial_after_tax_guaranteed_income: f64,
    pub aew_optimal: f64,
    pub aew_full_spia: f64,
    pub welfare_gain_dollars: f64,
    pub guaranteed_floor_share_at_85: f64,
}

/// Full output tuple of `optimize_annuitization`.
#[derive(Debug, Clone)]
pub struct OptimizationBundle {
    pub optimal: OptimalResult,
    pub opt_path: PathResult,
    pub full_path: PathResult,
    pub base_path: PathResult,
    pub ctx: LifecycleContext,
}

pub(crate) fn spia_net_flows_for_split(
    ctx: &LifecycleContext,
    split: &AnnuityFundingSplit,
    unit_path: &[f64],
) -> Vec<f64> {
    let ptax = &ctx.portfolio_tax;
    let (a_tr, a_tx, a_ro) = (split.traditional, split.taxable, split.roth);
    (0..unit_path.len())
        .map(|t| {
            (a_tr * ptax.trad_spia_net_factors[t]
                + a_tx * ptax.taxable_spia_net_factors[t]
                + a_ro * ptax.roth_spia_net_factors[t])
                * unit_path[t]
        })
        .collect()
}

fn euler_for_liquid(ctx: &LifecycleContext, liq: LiquidBucketProfile) -> EulerVectors {
    if (liq.liquid_ce_real_return - ctx.portfolio_tax.base_liquid.liquid_ce_real_return).abs()
        < RETURN_EQ_EPS
    {
        return ctx.base_euler.clone();
    }
    build_euler_vectors(
        &ctx.s_eff,
        ctx.params.real_rate,
        liq.liquid_ce_real_return,
        ctx.params.target_annual_spending,
        ctx.inv_g_up,
        ctx.inv_g_down,
    )
}

fn solve_yaari_drawdown(
    ctx: &LifecycleContext,
    drawdown_wealth_gross: f64,
    y_floor: &[f64],
    liq: LiquidBucketProfile,
    euler: &EulerVectors,
) -> (Vec<f64>, Vec<f64>, Option<usize>) {
    let n = y_floor.len();
    let w_net = liq.withdrawal_net_factor;
    let drawdown_net = drawdown_wealth_gross * w_net;
    if drawdown_net <= ZERO_WEALTH_EPS {
        return (y_floor.to_vec(), vec![0.0; n], None);
    }

    let pv_needed = |mult: f64| -> f64 {
        if mult <= EULER_ZERO_EPS {
            return 0.0;
        }
        let s_u = mult.powf(ctx.inv_g_up);
        let s_d = mult.powf(ctx.inv_g_down);
        let mut total = 0.0;
        for t in 0..n {
            let c_t = if mult * euler.s_tilt[t] >= 1.0 {
                s_u * euler.tilts_up[t]
            } else {
                s_d * euler.tilts_down[t]
            };
            if c_t > y_floor[t] {
                total += (c_t - y_floor[t]) * euler.liq_disc_factors[t];
            }
        }
        total
    };

    let est_ratio =
        (drawdown_net / (euler.df_sum * ctx.params.target_annual_spending).max(1.0) + 1.0).max(1.0);
    let mut lo = 0.0;
    let mut hi = est_ratio.powf(1.0 / ctx.inv_g_up).max(2.0);
    while pv_needed(hi) < drawdown_net && hi < MAX_BISECT_HI {
        hi *= 2.0;
    }
    for _ in 0..BISECT_ITERS {
        let mid = 0.5 * (lo + hi);
        if pv_needed(mid) < drawdown_net {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    let m0 = 0.5 * (lo + hi);
    let (s_u, s_d) = if m0 > EULER_ZERO_EPS {
        (m0.powf(ctx.inv_g_up), m0.powf(ctx.inv_g_down))
    } else {
        (0.0, 0.0)
    };
    let cons: Vec<f64> = (0..n)
        .map(|t| {
            let opt_c = if m0 * euler.s_tilt[t] >= 1.0 {
                s_u * euler.tilts_up[t]
            } else {
                s_d * euler.tilts_down[t]
            };
            y_floor[t].max(opt_c)
        })
        .collect();

    let mut bal_gross = vec![0.0; n];
    let mut b_next_net = 0.0;
    let disc_half = euler.disc_liq.powf(-HALF_YEAR);
    for t in (0..n).rev() {
        b_next_net = ((cons[t] - y_floor[t]) * disc_half + b_next_net / euler.disc_liq).max(0.0);
        bal_gross[t] = b_next_net / w_net;
    }
    let dep_off = bal_gross.iter().position(|&b| b <= 1.0);
    (cons, bal_gross, dep_off)
}

/// Evaluate a multi-account `(alpha, reserve_share)` allocation after taxes and inflation risk.
#[must_use]
pub fn evaluate_allocation(
    ctx: &LifecycleContext,
    alpha: f64,
    reserve_share: f64,
    wealth_override: Option<f64>,
) -> PathResult {
    evaluate_allocation_with_order(
        ctx,
        alpha,
        reserve_share,
        wealth_override,
        FundingOrder::Optimal,
    )
}

/// Evaluate a multi-account allocation using an explicit `FundingOrder`.
#[must_use]
pub fn evaluate_allocation_with_order(
    ctx: &LifecycleContext,
    alpha: f64,
    reserve_share: f64,
    wealth_override: Option<f64>,
    order: FundingOrder,
) -> PathResult {
    let w = wealth_override.unwrap_or(ctx.total_wealth);
    let n = ctx.unit_spia.len();
    let (split, spia_flows_net, liq, euler) = if alpha <= ZERO_WEALTH_EPS {
        (
            build_funding_split_with_order(&ctx.portfolio_tax, 0.0, order),
            vec![0.0; n],
            ctx.portfolio_tax.base_liquid,
            ctx.base_euler.clone(),
        )
    } else {
        let raw_split =
            build_funding_split_with_order(&ctx.portfolio_tax, alpha * ctx.total_wealth, order);
        let scale = w / ctx.total_wealth.max(ZERO_WEALTH_EPS);
        let split = if (scale - 1.0).abs() > RETURN_EQ_EPS {
            AnnuityFundingSplit {
                traditional: raw_split.traditional * scale,
                taxable: raw_split.taxable * scale,
                roth: raw_split.roth * scale,
                liquid_traditional: raw_split.liquid_traditional * scale,
                liquid_taxable: raw_split.liquid_taxable * scale,
                liquid_roth: raw_split.liquid_roth * scale,
                upfront_tax_dollars: raw_split.upfront_tax_dollars * scale,
                effective_after_tax_mwr: raw_split.effective_after_tax_mwr,
            }
        } else {
            raw_split
        };
        let flows = spia_net_flows_for_split(ctx, &split, &ctx.unit_spia);
        let rem = AccountBalances {
            traditional: split.liquid_traditional,
            taxable: split.liquid_taxable,
            roth: split.liquid_roth,
        };
        let liq = liquid_profile_for_balances(&ctx.portfolio_tax, rem);
        let euler = euler_for_liquid(ctx, liq);
        (split, flows, liq, euler)
    };

    let reserve_w = reserve_share * w;
    let drawdown_w = ((1.0 - alpha - reserve_share) * w).max(0.0);
    let res_inc_net = liq.reserve_real_return * reserve_w * liq.withdrawal_net_factor;
    let y_floor: Vec<f64> = (0..n)
        .map(|t| ctx.ss_flows[t] + spia_flows_net[t] + res_inc_net)
        .collect();
    let (cons, b_draw, dep_off) = solve_yaari_drawdown(ctx, drawdown_w, &y_floor, liq, &euler);
    let guar_pvs = remaining_guarantee_pvs(
        &spia_flows_net,
        ctx.params.period_certain_years,
        ctx.params.real_rate,
    );

    let (utility, exp_beq) = if alpha > ZERO_WEALTH_EPS && !ctx.unit_spia_infl_regimes.is_empty() {
        let (mut u_acc, mut b_acc) = (0.0, 0.0);
        for (&weight, regime_unit) in INFL_REGIME_WEIGHTS.iter().zip(&ctx.unit_spia_infl_regimes) {
            let reg_spia = spia_net_flows_for_split(ctx, &split, regime_unit);
            let reg_cons: Vec<f64> = (0..n)
                .map(|t| {
                    SUBSISTENCE_MIN
                        .max(SUBSISTENCE_SS_SHARE * ctx.ss_flows[t])
                        .max(cons[t] + reg_spia[t] - spia_flows_net[t])
                })
                .collect();
            let (u_r, b_r) = score_lifecycle_path(
                ctx,
                &PathScoreInput {
                    cons: &reg_cons,
                    b_draw_gross: &b_draw,
                    reserve_wealth_gross: reserve_w,
                    guar_pvs: &guar_pvs,
                    liquid_profile: liq,
                    spia_flows_net: Some(&reg_spia),
                },
            );
            u_acc += weight * u_r;
            b_acc += weight * b_r;
        }
        (u_acc, b_acc)
    } else {
        score_lifecycle_path(
            ctx,
            &PathScoreInput {
                cons: &cons,
                b_draw_gross: &b_draw,
                reserve_wealth_gross: reserve_w,
                guar_pvs: &guar_pvs,
                liquid_profile: liq,
                spia_flows_net: Some(&spia_flows_net),
            },
        )
    };

    PathResult {
        utility,
        consumption: cons,
        liquid_wealth: b_draw.iter().map(|&v| reserve_w + v).collect(),
        expected_bequest: exp_beq,
        depletion_age: dep_off.map(|off| ctx.params.purchase_age + off as u16),
    }
}

/// Choose optimal safe liquid reserve share `phi in [0, 1 - alpha]` for a fixed annuity share.
#[must_use]
pub fn best_reserve_for_alpha(
    ctx: &LifecycleContext,
    alpha: f64,
    wealth_override: Option<f64>,
) -> (f64, PathResult) {
    best_reserve_for_alpha_with_order(ctx, alpha, wealth_override, FundingOrder::Optimal)
}

/// Choose optimal safe liquid reserve share using an explicit `FundingOrder`.
#[must_use]
pub fn best_reserve_for_alpha_with_order(
    ctx: &LifecycleContext,
    alpha: f64,
    wealth_override: Option<f64>,
    order: FundingOrder,
) -> (f64, PathResult) {
    let w = wealth_override.unwrap_or(ctx.total_wealth);
    let max_res = (1.0 - alpha).max(0.0);
    let mut best_r = 0.0;
    let mut best_res = evaluate_allocation_with_order(ctx, alpha, 0.0, Some(w), order);
    let has_ltc = ctx.params.ltc_shock_prob > 0.0 && ctx.params.ltc_shock_cost > 0.0;
    if max_res <= ZERO_WEALTH_EPS || (ctx.params.bequest_strength <= 0.0 && !has_ltc) {
        return (best_r, best_res);
    }
    let w_net = if alpha <= ZERO_WEALTH_EPS {
        ctx.portfolio_tax.base_liquid.withdrawal_net_factor
    } else {
        let split =
            build_funding_split_with_order(&ctx.portfolio_tax, alpha * ctx.total_wealth, order);
        let rem = AccountBalances {
            traditional: split.liquid_traditional,
            taxable: split.liquid_taxable,
            roth: split.liquid_roth,
        };
        liquid_profile_for_balances(&ctx.portfolio_tax, rem).withdrawal_net_factor
    };
    let mut candidates: Vec<f64> = (1..=RESERVE_GRID_STEPS)
        .map(|k| max_res * (k as f64 / RESERVE_GRID_STEPS as f64))
        .collect();
    let target_res = if has_ltc {
        (ctx.params.ltc_shock_cost / w_net) / w
    } else {
        0.0
    };
    if target_res > 0.0 && target_res < max_res {
        candidates.push(target_res);
    }
    for r_share in candidates {
        let res = evaluate_allocation_with_order(ctx, alpha, r_share, Some(w), order);
        if res.utility > best_res.utility {
            best_r = r_share;
            best_res = res;
        }
    }
    (best_r, best_res)
}

/// Solve for Annuity Equivalent Wealth `lambda` s.t. `U(alpha=0, diversified; lambda * W) = target_utility`.
#[must_use]
pub fn solve_aew(ctx: &LifecycleContext, target_utility: f64, baseline_utility: f64) -> f64 {
    if (target_utility - baseline_utility).abs() <= UTILITY_TOL {
        return 1.0;
    }
    let no_annuity_u = |scale: f64| -> f64 {
        best_reserve_for_alpha(ctx, 0.0, Some(scale * ctx.total_wealth))
            .1
            .utility
    };
    let (mut lo, mut hi) = if target_utility > baseline_utility {
        let (lo_init, mut hi_init) = (1.0, AEW_MAX_FACTOR);
        while no_annuity_u(hi_init) < target_utility && hi_init < AEW_UPPER_CAP {
            hi_init *= 1.5;
        }
        (lo_init, hi_init)
    } else {
        let (mut lo_init, hi_init) = (0.05, 1.0);
        while no_annuity_u(lo_init) > target_utility && lo_init > AEW_LOWER_FLOOR {
            lo_init *= 0.5;
        }
        (lo_init, hi_init)
    };
    for _ in 0..AEW_BISECT_ITERS {
        let mid = 0.5 * (lo + hi);
        if no_annuity_u(mid) < target_utility {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn optimize_stage(
    ctx: &LifecycleContext,
    lo_a: f64,
    hi_a: f64,
    mut best: (f64, f64, PathResult),
    order: FundingOrder,
) -> (f64, f64, PathResult) {
    let span = hi_a - lo_a;
    if span <= ZERO_WEALTH_EPS {
        return best;
    }
    let mut candidates: Vec<f64> = (1..=ALPHA_COARSE_STEPS)
        .map(|step| lo_a + span * (step as f64 / ALPHA_COARSE_STEPS as f64))
        .collect();
    if ctx.params.ltc_shock_prob > 0.0 && ctx.params.ltc_shock_cost > 0.0 {
        let w_net = ctx.portfolio_tax.base_liquid.withdrawal_net_factor;
        let ltc_boundary = (1.0 - (ctx.params.ltc_shock_cost / w_net) / ctx.total_wealth).max(0.0);
        if ltc_boundary > lo_a && ltc_boundary < hi_a {
            candidates.push(ltc_boundary);
        }
    }
    for alpha in candidates {
        let (r_share, res) = best_reserve_for_alpha_with_order(ctx, alpha, None, order);
        if res.utility > best.2.utility {
            best = (alpha, r_share, res);
        }
    }
    if best.0 > lo_a {
        let half_win = 0.05 * span;
        let f_lo = (best.0 - half_win).max(lo_a);
        let f_hi = (best.0 + half_win).min(hi_a);
        for step in 0..=ALPHA_FINE_STEPS {
            let alpha = f_lo + (f_hi - f_lo) * (step as f64 / ALPHA_FINE_STEPS as f64);
            let (r_share, res) = best_reserve_for_alpha_with_order(ctx, alpha, None, order);
            if res.utility > best.2.utility {
                best = (alpha, r_share, res);
            }
        }
    }
    best
}

pub(crate) fn run_sequential_optimization(
    ctx: &LifecycleContext,
    order: FundingOrder,
) -> ((f64, f64, PathResult), f64, PathResult) {
    let (base_reserve, base_path) = best_reserve_for_alpha_with_order(ctx, 0.0, None, order);
    let mut best = (0.0, base_reserve, base_path.clone());
    let w = ctx.total_wealth;
    if w <= ZERO_WEALTH_EPS {
        return (best, base_reserve, base_path);
    }
    let (b1, b2) = match order {
        FundingOrder::Optimal | FundingOrder::TradFirst => (
            ctx.params.traditional_balance / w,
            (ctx.params.traditional_balance + ctx.params.taxable_balance) / w,
        ),
        FundingOrder::TaxableFirst => (
            ctx.params.taxable_balance / w,
            (ctx.params.taxable_balance + ctx.params.traditional_balance) / w,
        ),
    };
    if b1 > ZERO_WEALTH_EPS {
        best = optimize_stage(ctx, 0.0, b1, best, order);
    }
    if (best.0 - b1).abs() <= ZERO_WEALTH_EPS && (b2 - b1) > ZERO_WEALTH_EPS {
        best = optimize_stage(ctx, b1, b2, best, order);
    }
    if (best.0 - b2).abs() <= ZERO_WEALTH_EPS && (1.0 - b2) > ZERO_WEALTH_EPS {
        best = optimize_stage(ctx, b2, 1.0, best, order);
    }
    (best, base_reserve, base_path)
}

/// Sequentially optimize annuitization across tax buckets from a prebuilt `LifecycleContext`.
#[must_use]
pub fn optimize_from_context(
    ctx: LifecycleContext,
    compute_full_aew: bool,
    compute_aew: bool,
    order: FundingOrder,
) -> OptimizationBundle {
    let ((best_alpha, best_reserve, best_path), base_reserve, base_path) =
        run_sequential_optimization(&ctx, order);
    let w = ctx.total_wealth;
    let full_path = if compute_full_aew {
        evaluate_allocation_with_order(&ctx, 1.0, 0.0, None, order)
    } else {
        best_path.clone()
    };
    let aew_opt = if compute_aew {
        solve_aew(&ctx, best_path.utility, base_path.utility).max(1.0)
    } else {
        1.0
    };
    let aew_full = if compute_aew && compute_full_aew {
        solve_aew(&ctx, full_path.utility, base_path.utility)
    } else {
        aew_opt
    };
    let split = build_funding_split_with_order(&ctx.portfolio_tax, best_alpha * w, order);
    let spia_flows = spia_net_flows_for_split(&ctx, &split, &ctx.unit_spia);
    let rem_bal = AccountBalances {
        traditional: split.liquid_traditional,
        taxable: split.liquid_taxable,
        roth: split.liquid_roth,
    };
    let opt_liq = liquid_profile_for_balances(&ctx.portfolio_tax, rem_bal);
    let idx_85 = usize::from(AGE_85.saturating_sub(ctx.params.purchase_age))
        .min(best_path.consumption.len().saturating_sub(1));
    let guar_85 = ctx.ss_flows[idx_85] + spia_flows[idx_85];
    let init_spia_net = spia_flows.first().copied().unwrap_or(0.0);

    let optimal = OptimalResult {
        optimal_annuity_share: best_alpha,
        optimal_reserve_share: best_reserve,
        optimal_drawdown_share: (1.0 - best_alpha - best_reserve).max(0.0),
        base_reserve_share: base_reserve,
        annuity_traditional_dollars: split.traditional,
        annuity_taxable_dollars: split.taxable,
        annuity_roth_dollars: split.roth,
        liquid_traditional_dollars: split.liquid_traditional,
        liquid_taxable_dollars: split.liquid_taxable,
        liquid_roth_dollars: split.liquid_roth,
        effective_after_tax_mwr: split.effective_after_tax_mwr,
        liquid_equity_weight: ctx.portfolio_tax.liquid_equity_weight,
        liquid_ce_real_return: opt_liq.liquid_ce_real_return,
        upfront_tax_cost_dollars: split.upfront_tax_dollars,
        initial_after_tax_spia_income: init_spia_net,
        initial_after_tax_guaranteed_income: ctx.ss_flows.first().copied().unwrap_or(0.0)
            + init_spia_net,
        aew_optimal: aew_opt,
        aew_full_spia: aew_full,
        welfare_gain_dollars: (aew_opt - 1.0) * w,
        guaranteed_floor_share_at_85: (guar_85 / best_path.consumption[idx_85].max(1.0)).min(1.0),
    };
    OptimizationBundle {
        optimal,
        opt_path: best_path,
        full_path,
        base_path,
        ctx,
    }
}

/// Sequentially optimize annuitization across Traditional -> Taxable -> Roth buckets and solve AEW.
pub fn optimize_annuitization(
    params: &SpiaParams,
    pricing: Option<&SpiaPricing>,
    anchors: Option<&MortalityAnchors>,
    compute_full_aew: bool,
    allow_liquid_equities: bool,
) -> Result<OptimizationBundle, EngineError> {
    let default_anc = default_mortality_anchors();
    let anc = anchors.unwrap_or(&default_anc);
    let ctx = build_lifecycle_context(params, pricing, anc, allow_liquid_equities)?;
    Ok(optimize_from_context(
        ctx,
        compute_full_aew,
        true,
        FundingOrder::Optimal,
    ))
}

/// Ultra-fast exact recommended annuity dollars for sensitivity sparklines (skips AEW bisection).
pub fn evaluate_quick_annuity_dollars(
    params: &SpiaParams,
    anchors: Option<&MortalityAnchors>,
) -> Result<f64, EngineError> {
    let w = params.total_wealth();
    if w < MIN_INTERACTIVE_WEALTH {
        return Ok(0.0);
    }
    let default_anc = default_mortality_anchors();
    let anc = anchors.unwrap_or(&default_anc);
    let pricing = price_spia_with_anchors(params, anc)?;
    let ctx = build_lifecycle_context(params, Some(&pricing), anc, true)?;
    let (best, _, _) = run_sequential_optimization(&ctx, FundingOrder::Optimal);
    if best.0 < MIN_RECOMMENDED_SHARE {
        return Ok(0.0);
    }
    let threshold_u = best_reserve_for_alpha(&ctx, 0.0, Some(MIN_RECOMMENDED_AEW * w))
        .1
        .utility;
    Ok(if best.2.utility >= threshold_u {
        best.0 * w
    } else {
        0.0
    })
}

/// Batch helper evaluating an entire sparkline parameter slice in a single WASM call (`#5` sec. 1).
pub fn evaluate_quick_annuity_dollars_batch(
    params_list: &[SpiaParams],
    anchors: Option<&MortalityAnchors>,
) -> Result<Vec<f64>, EngineError> {
    let default_anc = default_mortality_anchors();
    let anc = anchors.unwrap_or(&default_anc);
    params_list
        .iter()
        .map(|p| evaluate_quick_annuity_dollars(p, Some(anc)))
        .collect()
}
