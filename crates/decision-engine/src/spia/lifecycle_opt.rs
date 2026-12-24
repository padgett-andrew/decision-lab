//! Sequential 3-bucket annuitization optimizer, exact after-tax AEW bisection,
//! and fast batch sparkline evaluators.

use crate::error::EngineError;
use crate::mortality::default_mortality_anchors;
use crate::spia::lifecycle::{
    evaluate_allocation_with_order, spia_net_flows_for_split, OptimalResult, OptimizationBundle,
    AEW_BISECT_ITERS, AEW_LOWER_FLOOR, AEW_MAX_FACTOR, AEW_UPPER_CAP, AGE_85, ALPHA_COARSE_STEPS,
    ALPHA_FINE_STEPS, MIN_INTERACTIVE_WEALTH, MIN_RECOMMENDED_AEW, MIN_RECOMMENDED_SHARE,
    RESERVE_GRID_STEPS, UTILITY_TOL, ZERO_WEALTH_EPS,
};
use crate::spia::pricing::{price_spia_with_anchors, SpiaParams, SpiaPricing};
use crate::spia::tax_location::{build_funding_split_with_order, liquid_profile_for_balances};
use crate::spia::utility::{build_lifecycle_context, LifecycleContext, PathResult};
use crate::types::{AccountBalances, FundingOrder, MortalityAnchors};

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
