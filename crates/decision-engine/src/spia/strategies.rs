//! Pure 5-strategy after-tax counterfactual comparison, age trajectory, and WASM `evaluate_spia`.
//! Mirrors Python `spia_annuities/strategies.py` and `apadgett-com/src/scripts/spia-lab/math.ts`.

use serde::{Deserialize, Serialize};

use crate::error::EngineError;
use crate::mortality::{default_mortality_anchors, survival_curve_with_anchors};
use crate::spia::bridge::{
    evaluate_early_retirement_bridge, EarlyRetirementBridge, BRIDGE_GROWTH_PREMIUM,
    BRIDGE_GROWTH_VOL,
};
use crate::spia::lifecycle::{
    optimize_annuitization, solve_aew, OptimalResult, MIN_INTERACTIVE_WEALTH,
};
use crate::spia::pricing::{
    price_spia_with_anchors, tips_ladder_pv_factor, SpiaParams, SpiaPricing,
};
use crate::spia::tax_location::{
    merton_after_tax_ce_return, portfolio_tax_drag, EQUITY_100_PREMIUM, EQUITY_100_VOL, HALF_YEAR,
    PORTFOLIO_60_40_EQUITY_PREMIUM, PORTFOLIO_60_40_VOL, RISK_NEUTRAL_EPS,
};
use crate::spia::utility::{score_lifecycle_path, LifecycleContext, PathResult, PathScoreInput};
use crate::types::{AccountType, MortalityAnchors, MortalityBasis, StrategyId};

const EQUITY_WEIGHT_100: f64 = 1.0;
const EQUITY_WEIGHT_60_40: f64 = 0.60;
const BRIDGE_GROWTH_EQUITY_WEIGHT: f64 = 0.80;
const MIN_AMORT_HORIZON: u16 = 10;
const MIN_CE_RETURN: f64 = -0.90;
const MIN_HALF_GROWTH: f64 = 0.30;
const AGE_80: u16 = 80;
const AGE_85: u16 = 85;
const AGE_95: u16 = 95;
const TRAJECTORY_MAX_AGE: u16 = 100;

/// Deterministic after-tax counterfactual comparison metrics for one retirement income strategy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct StrategySummary {
    pub strategy_id: StrategyId,
    pub label: String,
    pub annuity_share: f64,
    pub initial_annual_real_income: f64,
    pub income_at_85_real: f64,
    pub income_at_95_real: f64,
    pub expected_real_bequest: f64,
    pub liquidity_at_age_80: f64,
    pub aew: f64,
    pub shortfall_age: Option<u16>,
}

/// Annual after-tax real income and survival trajectory from `purchase_age` through age 100.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgeTrajectory {
    pub ages: Vec<u16>,
    pub survival_buyer: Vec<f64>,
    pub survival_general_pop: Vec<f64>,
    pub income_tips_ladder: Vec<f64>,
    pub income_pre_ss_bridge: Option<Vec<f64>>,
    pub income_optimal_spia: Vec<f64>,
    pub income_full_spia: Vec<f64>,
    pub income_ss_floor: Vec<f64>,
}

/// Interactive WASM evaluation response matching `apadgett-com/src/scripts/spia-lab/types.ts`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct SpiaEvaluation {
    pub total_wealth: f64,
    pub pricing: SpiaPricing,
    pub optimal: OptimalResult,
    pub strategies: Vec<StrategySummary>,
    pub early_bridge: Option<EarlyRetirementBridge>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StrategyLabelStyle {
    Interactive,
    StudyBundle,
}

fn simulate_target_portfolio(
    ctx: &LifecycleContext,
    equity_premium: f64,
    volatility: f64,
    equity_weight: f64,
) -> PathResult {
    let p = &ctx.params;
    let base_liq = ctx.portfolio_tax.base_liquid;
    let w_net = base_liq.withdrawal_net_factor;
    let n = ctx.mid_year_survival.len();
    let drag = base_liq.taxable_after_tax_weight
        * portfolio_tax_drag(
            AccountType::Taxable,
            equity_weight,
            p.real_rate,
            p.marginal_tax_rate,
        );
    let r_ce = merton_after_tax_ce_return(
        p.real_rate,
        p.risk_aversion,
        equity_premium,
        volatility,
        drag,
    );
    let half_growth = if r_ce > MIN_CE_RETURN {
        (1.0 + r_ce).powf(HALF_YEAR)
    } else {
        MIN_HALF_GROWTH
    };
    let mut bal = ctx.total_wealth;
    let mut cons = Vec::with_capacity(n);
    let mut liq = Vec::with_capacity(n);
    let mut shortfall_age = None;

    for (t, &ss_t) in ctx.ss_flows.iter().enumerate().take(n) {
        liq.push(bal);
        let gap_net = (p.target_annual_spending - ss_t).max(0.0);
        let want_net = if p.risk_aversion >= RISK_NEUTRAL_EPS {
            let age_t = p.purchase_age + t as u16;
            let rem_years = p.planning_age.saturating_sub(age_t).max(MIN_AMORT_HORIZON);
            let pv = tips_ladder_pv_factor(rem_years, r_ce.max(0.0)).unwrap_or(1.0);
            gap_net.max((bal * w_net) / pv)
        } else {
            gap_net
        };
        let want_gross = want_net / w_net;
        let draw_gross = if bal > 1.0 {
            let max_draw = bal * half_growth;
            let d = want_gross.min(max_draw);
            bal = ((max_draw - d) * half_growth).max(0.0);
            d
        } else {
            0.0
        };
        let draw_net = draw_gross * w_net;
        if draw_net < gap_net - 1.0 && shortfall_age.is_none() {
            shortfall_age = Some(p.purchase_age + t as u16);
        }
        cons.push(ss_t + draw_net);
    }
    let zeros = vec![0.0; n];
    let (utility, expected_bequest) = score_lifecycle_path(
        ctx,
        &PathScoreInput {
            cons: &cons,
            b_draw_gross: &liq,
            reserve_wealth_gross: 0.0,
            guar_pvs: &zeros,
            liquid_profile: base_liq,
            spia_flows_net: None,
        },
    );
    PathResult {
        utility,
        consumption: cons,
        liquid_wealth: liq,
        expected_bequest,
        depletion_age: shortfall_age,
    }
}

fn simulate_tips_ladder(ctx: &LifecycleContext) -> PathResult {
    let p = &ctx.params;
    let base_liq = ctx.portfolio_tax.base_liquid;
    let (w_net, r_res) = (base_liq.withdrawal_net_factor, base_liq.reserve_real_return);
    let n = ctx.mid_year_survival.len();
    let tips_years_u16 = p.planning_age.saturating_sub(p.purchase_age).max(1);
    let tips_years = usize::from(tips_years_u16);
    let bridge_years_u16 = p
        .ss_start_age
        .saturating_sub(p.purchase_age)
        .min(tips_years_u16);
    let bridge_years = usize::from(bridge_years_u16);
    let pv_all = tips_ladder_pv_factor(tips_years_u16, r_res).unwrap_or(1.0);
    let pv_bridge = if bridge_years_u16 > 0 {
        tips_ladder_pv_factor(bridge_years_u16, r_res).unwrap_or(0.0)
    } else {
        0.0
    };
    let w_after = ctx.total_wealth * w_net;
    let c_level = (w_after + p.ss_annual_real * (pv_all - pv_bridge)) / pv_all;

    let mut bal = ctx.total_wealth;
    let mut cons = Vec::with_capacity(n);
    let mut liq = Vec::with_capacity(n);
    let mut shortfall_age = None;
    let half_growth = (1.0 + r_res).powf(HALF_YEAR);

    for (t, &ss_t) in ctx.ss_flows.iter().enumerate().take(n) {
        liq.push(bal);
        let draw_gross = if t < tips_years && bal > 1.0 {
            let want_net = if c_level >= p.ss_annual_real || bridge_years == 0 {
                (c_level - ss_t).max(0.0)
            } else if t < bridge_years {
                w_after / pv_bridge
            } else {
                0.0
            };
            let want_gross = want_net / w_net;
            let max_draw = bal * half_growth;
            let d = want_gross.min(max_draw);
            bal = ((max_draw - d) * half_growth).max(0.0);
            if d * w_net < want_net - 1.0 && shortfall_age.is_none() {
                shortfall_age = Some(p.purchase_age + t as u16);
            }
            d
        } else {
            if shortfall_age.is_none() && t >= tips_years {
                shortfall_age = Some(p.purchase_age + t as u16);
            }
            0.0
        };
        cons.push(ss_t + draw_gross * w_net);
    }
    let zeros = vec![0.0; n];
    let (utility, expected_bequest) = score_lifecycle_path(
        ctx,
        &PathScoreInput {
            cons: &cons,
            b_draw_gross: &liq,
            reserve_wealth_gross: 0.0,
            guar_pvs: &zeros,
            liquid_profile: base_liq,
            spia_flows_net: None,
        },
    );
    PathResult {
        utility,
        consumption: cons,
        liquid_wealth: liq,
        expected_bequest,
        depletion_age: shortfall_age,
    }
}

fn simulate_pre_ss_bridge(ctx: &LifecycleContext) -> PathResult {
    let p = &ctx.params;
    let base_liq = ctx.portfolio_tax.base_liquid;
    let (w_net, r_res) = (base_liq.withdrawal_net_factor, base_liq.reserve_real_return);
    let n = ctx.mid_year_survival.len();
    let bridge_years_u16 = p.ss_start_age.saturating_sub(p.purchase_age).max(1);
    let bridge_years = usize::from(bridge_years_u16);
    let pv_bridge = tips_ladder_pv_factor(bridge_years_u16, r_res).unwrap_or(1.0);
    let bridge_annual_net = if p.ss_annual_real > 0.0 {
        p.target_annual_spending.min(p.ss_annual_real)
    } else {
        p.target_annual_spending
    };
    let mut bridge_bal = ctx
        .total_wealth
        .min((bridge_annual_net / w_net) * pv_bridge);
    let bridge_pay_gross = bridge_bal / pv_bridge;
    let mut growth_bal = (ctx.total_wealth - bridge_bal).max(0.0);

    let growth_drag = base_liq.taxable_after_tax_weight
        * portfolio_tax_drag(
            AccountType::Taxable,
            BRIDGE_GROWTH_EQUITY_WEIGHT,
            p.real_rate,
            p.marginal_tax_rate,
        );
    let r_ce_g = merton_after_tax_ce_return(
        p.real_rate,
        p.risk_aversion,
        BRIDGE_GROWTH_PREMIUM,
        BRIDGE_GROWTH_VOL,
        growth_drag,
    );
    let hg_tips = (1.0 + r_res).powf(HALF_YEAR);
    let hg_growth = if r_ce_g > MIN_CE_RETURN {
        (1.0 + r_ce_g).powf(HALF_YEAR)
    } else {
        MIN_HALF_GROWTH
    };
    let mut cons = Vec::with_capacity(n);
    let mut liq = Vec::with_capacity(n);
    let mut shortfall_age = None;

    for (t, &ss_t) in ctx.ss_flows.iter().enumerate().take(n) {
        liq.push(bridge_bal + growth_bal);
        let draw_b = if t < bridge_years && bridge_bal > 1.0 {
            let max_b = bridge_bal * hg_tips;
            let d = bridge_pay_gross.min(max_b);
            bridge_bal = ((max_b - d) * hg_tips).max(0.0);
            d
        } else {
            0.0
        };
        let gap_g_net = (p.target_annual_spending - ss_t - draw_b * w_net).max(0.0);
        let want_g_net = if p.risk_aversion >= RISK_NEUTRAL_EPS {
            let age_t = p.purchase_age + t as u16;
            let rem_years = p.planning_age.saturating_sub(age_t).max(MIN_AMORT_HORIZON);
            let pv = tips_ladder_pv_factor(rem_years, r_ce_g.max(0.0)).unwrap_or(1.0);
            gap_g_net.max((growth_bal * w_net) / pv)
        } else {
            gap_g_net
        };
        let want_g_gross = want_g_net / w_net;
        let draw_g = if growth_bal > 1.0 {
            let max_g = growth_bal * hg_growth;
            let d = want_g_gross.min(max_g);
            growth_bal = ((max_g - d) * hg_growth).max(0.0);
            d
        } else {
            0.0
        };
        let total_inc = ss_t + (draw_b + draw_g) * w_net;
        if total_inc < p.target_annual_spending - 1.0 && shortfall_age.is_none() {
            shortfall_age = Some(p.purchase_age + t as u16);
        }
        cons.push(total_inc);
    }
    let zeros = vec![0.0; n];
    let (utility, expected_bequest) = score_lifecycle_path(
        ctx,
        &PathScoreInput {
            cons: &cons,
            b_draw_gross: &liq,
            reserve_wealth_gross: 0.0,
            guar_pvs: &zeros,
            liquid_profile: base_liq,
            spia_flows_net: None,
        },
    );
    PathResult {
        utility,
        consumption: cons,
        liquid_wealth: liq,
        expected_bequest,
        depletion_age: shortfall_age,
    }
}

fn build_strategy_rows(
    ctx: &LifecycleContext,
    optimal: &OptimalResult,
    opt_path: &PathResult,
    full_path: &PathResult,
    base_path: &PathResult,
    style: StrategyLabelStyle,
) -> (Vec<StrategySummary>, PathResult, Option<PathResult>) {
    let p = &ctx.params;
    let path_eq =
        simulate_target_portfolio(ctx, EQUITY_100_PREMIUM, EQUITY_100_VOL, EQUITY_WEIGHT_100);
    let aew_eq = solve_aew(ctx, path_eq.utility, base_path.utility);

    let path_60 = simulate_target_portfolio(
        ctx,
        PORTFOLIO_60_40_EQUITY_PREMIUM,
        PORTFOLIO_60_40_VOL,
        EQUITY_WEIGHT_60_40,
    );
    let aew_60 = solve_aew(ctx, path_60.utility, base_path.utility);

    let path_tips = simulate_tips_ladder(ctx);
    let aew_tips = solve_aew(ctx, path_tips.utility, base_path.utility);

    let has_bridge = p.purchase_age < p.ss_start_age && p.ss_annual_real > 0.0;
    let path_bridge = has_bridge.then(|| simulate_pre_ss_bridge(ctx));
    let aew_bridge = path_bridge
        .as_ref()
        .map(|pb| solve_aew(ctx, pb.utility, base_path.utility));

    let n = ctx.mid_year_survival.len();
    let idx_80 = usize::from(AGE_80.saturating_sub(p.purchase_age)).min(n.saturating_sub(1));
    let idx_85 = usize::from(AGE_85.saturating_sub(p.purchase_age)).min(n.saturating_sub(1));
    let idx_95 = usize::from(AGE_95.saturating_sub(p.purchase_age)).min(n.saturating_sub(1));

    let make_row =
        |sid: StrategyId, label: String, share: f64, path: &PathResult, aew: f64| StrategySummary {
            strategy_id: sid,
            label,
            annuity_share: share,
            initial_annual_real_income: path.consumption[0],
            income_at_85_real: path.consumption[idx_85],
            income_at_95_real: path.consumption[idx_95],
            expected_real_bequest: path.expected_bequest,
            liquidity_at_age_80: path.liquid_wealth[idx_80],
            aew,
            shortfall_age: if matches!(sid, StrategyId::OptimalPartialSpia | StrategyId::FullSpia) {
                None
            } else {
                path.depletion_age
            },
        };

    let opt_pct = (optimal.optimal_annuity_share * 100.0).round_ties_even() as i64;
    let (lbl_eq, lbl_60, lbl_bridge, lbl_tips, lbl_opt, lbl_full) = match style {
        StrategyLabelStyle::Interactive => (
            "100% equities".to_string(),
            "60/40 portfolio".to_string(),
            format!("Bridge + stocks ({}–{})", p.purchase_age, p.ss_start_age),
            format!("Bond ladder to {}", p.planning_age),
            format!("Suggested split ({opt_pct}%)"),
            "Full annuity (100%)".to_string(),
        ),
        StrategyLabelStyle::StudyBundle => (
            "100% Equities".to_string(),
            "60/40 Portfolio".to_string(),
            format!(
                "Pre-SS Bridge ({}→{}) + Equities",
                p.purchase_age, p.ss_start_age
            ),
            format!("Safe TIPS Ladder (to Age {})", p.planning_age),
            format!("Optimal Partial Annuity ({opt_pct}%)"),
            "Full Annuity (100% SPIA)".to_string(),
        ),
    };

    let mid_row = match (&path_bridge, aew_bridge) {
        (Some(pb), Some(ab)) => make_row(StrategyId::PreSsBridge, lbl_bridge, 0.0, pb, ab),
        _ => make_row(StrategyId::TipsLadder, lbl_tips, 0.0, &path_tips, aew_tips),
    };
    let rows = vec![
        make_row(StrategyId::Equities100, lbl_eq, 0.0, &path_eq, aew_eq),
        make_row(StrategyId::SelfInsure6040, lbl_60, 0.0, &path_60, aew_60),
        mid_row,
        make_row(
            StrategyId::OptimalPartialSpia,
            lbl_opt,
            optimal.optimal_annuity_share,
            opt_path,
            optimal.aew_optimal,
        ),
        make_row(
            StrategyId::FullSpia,
            lbl_full,
            1.0,
            full_path,
            optimal.aew_full_spia,
        ),
    ];
    (rows, path_tips, path_bridge)
}

/// Interactive WASM entrypoint matching `apadgett-com/src/scripts/spia-lab/math.ts:evaluateSpia`.
/// Includes the `$10k` / zero-wealth guard (`#5` section 1).
pub fn evaluate_spia(
    params: &SpiaParams,
    anchors: Option<&MortalityAnchors>,
    include_strategies: bool,
) -> Result<SpiaEvaluation, EngineError> {
    let default_anc = default_mortality_anchors();
    let anc = anchors.unwrap_or(&default_anc);
    let wealth = params.total_wealth();
    let pricing = price_spia_with_anchors(params, anc)?;
    let early_bridge = evaluate_early_retirement_bridge(params, Some(anc))?;

    if wealth < MIN_INTERACTIVE_WEALTH {
        return Ok(SpiaEvaluation {
            total_wealth: wealth,
            optimal: OptimalResult {
                optimal_annuity_share: 0.0,
                optimal_reserve_share: 0.0,
                optimal_drawdown_share: 0.0,
                base_reserve_share: 0.0,
                annuity_traditional_dollars: 0.0,
                annuity_taxable_dollars: 0.0,
                annuity_roth_dollars: 0.0,
                liquid_traditional_dollars: params.traditional_balance,
                liquid_taxable_dollars: params.taxable_balance,
                liquid_roth_dollars: params.roth_balance,
                effective_after_tax_mwr: pricing.after_tax_mwr_buyer,
                liquid_equity_weight: 0.6,
                liquid_ce_real_return: params.real_rate,
                upfront_tax_cost_dollars: 0.0,
                initial_after_tax_spia_income: 0.0,
                initial_after_tax_guaranteed_income: if params.purchase_age >= params.ss_start_age {
                    params.ss_annual_real
                } else {
                    0.0
                },
                aew_optimal: 1.0,
                aew_full_spia: 1.0,
                welfare_gain_dollars: 0.0,
                guaranteed_floor_share_at_85: 0.0,
            },
            pricing,
            strategies: Vec::new(),
            early_bridge,
        });
    }

    let bundle =
        optimize_annuitization(params, Some(&pricing), Some(anc), include_strategies, true)?;
    if !include_strategies {
        return Ok(SpiaEvaluation {
            total_wealth: wealth,
            pricing,
            optimal: bundle.optimal,
            strategies: Vec::new(),
            early_bridge,
        });
    }
    let (strategies, _, _) = build_strategy_rows(
        &bundle.ctx,
        &bundle.optimal,
        &bundle.opt_path,
        &bundle.full_path,
        &bundle.base_path,
        StrategyLabelStyle::Interactive,
    );
    Ok(SpiaEvaluation {
        total_wealth: wealth,
        pricing,
        optimal: bundle.optimal,
        strategies,
        early_bridge,
    })
}

/// Evaluate all 5 canonical Study 03 strategies and annual age trajectory (matching `strategies.py`).
pub fn evaluate_strategies_with_trajectory(
    params: &SpiaParams,
    pricing: Option<&SpiaPricing>,
    anchors: Option<&MortalityAnchors>,
) -> Result<(OptimalResult, Vec<StrategySummary>, AgeTrajectory), EngineError> {
    let default_anc = default_mortality_anchors();
    let anc = anchors.unwrap_or(&default_anc);
    let pr = match pricing {
        Some(p) => p.clone(),
        None => price_spia_with_anchors(params, anc)?,
    };
    let bundle = optimize_annuitization(params, Some(&pr), Some(anc), true, true)?;
    let curve_pop = survival_curve_with_anchors(
        params.purchase_age,
        params.sex,
        MortalityBasis::GeneralPop,
        1.0,
        anc,
    )?;
    let (strategies, path_tips, path_bridge) = build_strategy_rows(
        &bundle.ctx,
        &bundle.optimal,
        &bundle.opt_path,
        &bundle.full_path,
        &bundle.base_path,
        StrategyLabelStyle::StudyBundle,
    );

    let n = bundle.ctx.mid_year_survival.len();
    let end_age = TRAJECTORY_MAX_AGE.min(params.purchase_age + n as u16 - 1);
    let n_traj = usize::from(end_age - params.purchase_age) + 1;
    let trajectory = AgeTrajectory {
        ages: (0..n_traj)
            .map(|t| params.purchase_age + t as u16)
            .collect(),
        survival_buyer: bundle.ctx.curve.survival[..n_traj].to_vec(),
        survival_general_pop: curve_pop.survival[..n_traj].to_vec(),
        income_tips_ladder: path_tips.consumption[..n_traj].to_vec(),
        income_pre_ss_bridge: path_bridge.map(|pb| pb.consumption[..n_traj].to_vec()),
        income_optimal_spia: bundle.opt_path.consumption[..n_traj].to_vec(),
        income_full_spia: bundle.full_path.consumption[..n_traj].to_vec(),
        income_ss_floor: bundle.ctx.ss_flows[..n_traj].to_vec(),
    };
    Ok((bundle.optimal, strategies, trajectory))
}
