//! Couples Joint-and-Survivor SPIA pricing, lifecycle optimization, and income-floor trajectories.
//! Supports 50%/75%/100% survivor continuation via `crate::mortality::joint_survival_curve` and
//! `joint_annuity_pv_factor`, falling back cleanly to single-life when `partner` is `None`.

use serde::{Deserialize, Serialize};

use crate::error::EngineError;
use crate::mortality::{
    default_mortality_anchors, joint_annuity_pv_factor, joint_survival_curve_with_anchors,
    survival_curve_with_anchors,
};
use crate::spia::bridge::{evaluate_early_retirement_bridge, EarlyRetirementBridge};
use crate::spia::lifecycle::{
    evaluate_allocation_with_order, optimize_from_context, solve_aew, spia_net_flows_for_split,
    OptimalResult, MIN_INTERACTIVE_WEALTH,
};
use crate::spia::pricing::{
    after_tax_breakeven_pv_age, breakeven_age, real_payout_path_per_dollar, tips_ladder_pv_factor,
    SpiaParams, SpiaPricing,
};
use crate::spia::strategies::evaluate_spia;
use crate::spia::tax_location::{
    build_funding_split_with_order, build_portfolio_tax_context, SpiaContractTaxInput, HALF_YEAR,
    UNIT_PREMIUM,
};
use crate::spia::utility::{build_lifecycle_context_custom, LifecycleContext};
use crate::types::{
    AccountType, FundingOrder, JointSurvivalCurve, MortalityAnchors, MortalityBasis, Sex,
    SurvivorReductionRule, ZERO_BAL_EPS,
};

/// Partner actuarial and Social Security inputs for Joint-and-Survivor SPIA evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct PartnerSpiaInput {
    pub age: u16,
    #[serde(default)]
    pub sex: Sex,
    #[serde(default = "default_one")]
    pub health_multiplier: f64,
    #[serde(default)]
    pub ss_annual_real: f64,
    #[serde(default = "default_fra")]
    pub ss_start_age: u16,
    /// Survivor continuation fraction (`0.50`, `0.75`, `1.00`; `0.0` falls back to single-life).
    #[serde(default = "default_survivor_pct")]
    pub survivor_pct: f64,
    #[serde(default)]
    pub reduction_rule: SurvivorReductionRule,
}

const fn default_one() -> f64 {
    1.0
}
const fn default_fra() -> u16 {
    67
}
const fn default_survivor_pct() -> f64 {
    1.0
}

/// Request payload for `evaluate_spia_couples` (supports both single-life fallback and couples J&S).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct CouplesSpiaInput {
    pub primary: SpiaParams,
    #[serde(default)]
    pub partner: Option<PartnerSpiaInput>,
    #[serde(default)]
    pub funding_order: FundingOrder,
    /// Optional user-selected annuity share (`0.0..=1.0`) to evaluate alongside the optimum.
    #[serde(default)]
    pub override_annuity_share: Option<f64>,
}

/// Annual income-floor point for the `SpiaIncomeFloorChart` stacked area view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct SpiaIncomeFloorPoint {
    pub age: u16,
    pub social_security: f64,
    pub annuity: f64,
    pub portfolio_drawdown: f64,
    pub total_income: f64,
    pub survival_prob: f64,
}

/// Selected-share evaluation metrics when comparing a user slider choice vs. optimal split.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct SelectedAllocationSummary {
    pub annuity_share: f64,
    pub annuity_dollars: f64,
    pub annuity_traditional_dollars: f64,
    pub annuity_taxable_dollars: f64,
    pub annuity_roth_dollars: f64,
    pub upfront_tax_cost_dollars: f64,
    pub initial_after_tax_spia_income: f64,
    pub aew: f64,
    pub liquid_share_kept: f64,
}

/// Result returned by `evaluate_spia_couples` for both Personal Finance SPIA Lab and WASM callers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct CouplesSpiaResult {
    pub is_joint: bool,
    pub survivor_pct: f64,
    pub total_wealth: f64,
    pub pricing: SpiaPricing,
    pub optimal: OptimalResult,
    pub selected: SelectedAllocationSummary,
    pub income_floor_series: Vec<SpiaIncomeFloorPoint>,
    pub early_bridge: Option<EarlyRetirementBridge>,
}

fn household_ss_schedule(
    primary: &SpiaParams,
    partner: &PartnerSpiaInput,
    joint: &JointSurvivalCurve,
) -> Vec<f64> {
    let n = joint.mid_year_joint_last.len();
    (0..n)
        .map(|t| {
            let p_age = primary.purchase_age + t as u16;
            let s_age = partner.age + t as u16;
            let ss_p = if p_age >= primary.ss_start_age {
                primary.ss_annual_real
            } else {
                0.0
            };
            let ss_s = if s_age >= partner.ss_start_age {
                partner.ss_annual_real
            } else {
                0.0
            };
            // Conditional expected household SS given at least one spouse is alive:
            // both alive -> ss_p + ss_s; one alive -> survivor step-up max(ss_p, ss_s).
            let s_last = joint.mid_year_joint_last[t];
            if s_last <= ZERO_BAL_EPS {
                return ss_p.max(ss_s);
            }
            let both = joint.mid_year_joint_first[t];
            let one = joint.mid_year_only_primary[t] + joint.mid_year_only_partner[t];
            (both * (ss_p + ss_s) + one * ss_p.max(ss_s)) / s_last
        })
        .collect()
}

fn build_income_floor_series(
    ctx: &LifecycleContext,
    annuity_share: f64,
    order: FundingOrder,
    survival_probs: &[f64],
) -> (SelectedAllocationSummary, Vec<SpiaIncomeFloorPoint>) {
    let w = ctx.total_wealth;
    let alpha = annuity_share.clamp(0.0, 1.0);
    let split = build_funding_split_with_order(&ctx.portfolio_tax, alpha * w, order);
    let spia_flows = spia_net_flows_for_split(ctx, &split, &ctx.unit_spia);
    let base_u = evaluate_allocation_with_order(ctx, 0.0, 0.0, None, order).utility;
    let sel_path = evaluate_allocation_with_order(ctx, alpha, 0.0, None, order);
    let aew = if w < MIN_INTERACTIVE_WEALTH {
        1.0
    } else {
        solve_aew(ctx, sel_path.utility, base_u)
    };
    let n = ctx.mid_year_survival.len();
    let max_age = ctx.params.planning_age.max(95);
    let n_pts = usize::from(max_age.saturating_sub(ctx.params.purchase_age) + 1).min(n);

    let series = (0..n_pts)
        .map(|t| {
            let ss = ctx.ss_flows[t];
            let ann = spia_flows[t];
            let total = sel_path.consumption[t];
            let draw = (total - ss - ann).max(0.0);
            SpiaIncomeFloorPoint {
                age: ctx.params.purchase_age + t as u16,
                social_security: ss,
                annuity: ann,
                portfolio_drawdown: draw,
                total_income: total,
                survival_prob: survival_probs.get(t).copied().unwrap_or(0.0),
            }
        })
        .collect();

    let summary = SelectedAllocationSummary {
        annuity_share: alpha,
        annuity_dollars: split.total_annuity(),
        annuity_traditional_dollars: split.traditional,
        annuity_taxable_dollars: split.taxable,
        annuity_roth_dollars: split.roth,
        upfront_tax_cost_dollars: split.upfront_tax_dollars,
        initial_after_tax_spia_income: spia_flows.first().copied().unwrap_or(0.0),
        aew,
        liquid_share_kept: (1.0 - alpha).max(0.0),
    };
    (summary, series)
}

/// Evaluate SPIA economics for either a single individual (`partner == None` or `survivor_pct <= 0`)
/// or a couple purchasing a Joint-and-Survivor (`50%` / `75%` / `100%`) SPIA.
pub fn evaluate_spia_couples(
    input: &CouplesSpiaInput,
    anchors: Option<&MortalityAnchors>,
) -> Result<CouplesSpiaResult, EngineError> {
    let default_anc = default_mortality_anchors();
    let anc = anchors.unwrap_or(&default_anc);
    input.primary.validate_interactive()?;

    let active_partner = input.partner.as_ref().filter(|pt| pt.survivor_pct > 0.0);
    let mut resolved_primary = input.primary.clone();
    resolved_primary.marginal_tax_rate = input.primary.resolved_marginal_tax_rate(
        active_partner.map(|pt| pt.age),
        active_partner.map_or(0.0, |pt| pt.ss_annual_real),
    );
    let primary = &resolved_primary;

    let Some(partner) = active_partner else {
        // Clean single-life fallback
        let eval = evaluate_spia(primary, Some(anc), false)?;
        let c_buyer = survival_curve_with_anchors(
            primary.purchase_age,
            primary.sex,
            MortalityBasis::GeneralPop,
            primary.health_multiplier,
            anc,
        )?;
        let n = c_buyer.mid_year_survival.len();
        let ss_flows = (0..n)
            .map(|t| {
                if primary.purchase_age + t as u16 >= primary.ss_start_age {
                    primary.ss_annual_real
                } else {
                    0.0
                }
            })
            .collect();
        let ctx = build_lifecycle_context_custom(
            primary,
            eval.pricing.clone(),
            c_buyer.clone(),
            c_buyer.mid_year_survival.clone(),
            c_buyer.death_probs.clone(),
            ss_flows,
            true,
        );
        let opt_bundle = optimize_from_context(ctx.clone(), true, true, input.funding_order);
        let sel_share = input
            .override_annuity_share
            .unwrap_or(opt_bundle.optimal.optimal_annuity_share);
        let (selected, income_floor_series) =
            build_income_floor_series(&ctx, sel_share, input.funding_order, &c_buyer.survival);
        return Ok(CouplesSpiaResult {
            is_joint: false,
            survivor_pct: 0.0,
            total_wealth: eval.total_wealth,
            pricing: eval.pricing,
            optimal: if eval.total_wealth < MIN_INTERACTIVE_WEALTH {
                eval.optimal
            } else {
                opt_bundle.optimal
            },
            selected,
            income_floor_series,
            early_bridge: eval.early_bridge,
        });
    };

    // Couples Joint-and-Survivor path
    let joint_pop = joint_survival_curve_with_anchors(
        primary.purchase_age,
        primary.sex,
        1.0,
        partner.age,
        partner.sex,
        1.0,
        MortalityBasis::GeneralPop,
        anc,
    )?;
    let joint_ann = joint_survival_curve_with_anchors(
        primary.purchase_age,
        primary.sex,
        1.0,
        partner.age,
        partner.sex,
        1.0,
        MortalityBasis::Annuitant,
        anc,
    )?;
    let joint_buyer = joint_survival_curve_with_anchors(
        primary.purchase_age,
        primary.sex,
        primary.health_multiplier,
        partner.age,
        partner.sex,
        partner.health_multiplier,
        MortalityBasis::GeneralPop,
        anc,
    )?;

    let pv_fn = |jc: &JointSurvivalCurve| {
        joint_annuity_pv_factor(
            jc,
            partner.survivor_pct,
            partner.reduction_rule,
            primary.real_rate,
            primary.inflation_rate,
            primary.cola_mode,
            primary.period_certain_years,
        )
    };
    let (pv_pop, pv_ann, pv_buyer) = (pv_fn(&joint_pop)?, pv_fn(&joint_ann)?, pv_fn(&joint_buyer)?);

    let fair_pop = 1.0 / pv_pop;
    let fair_ann = 1.0 / pv_ann;
    let market_rate = (1.0 - primary.insurer_load) * fair_ann;
    let tips_years = primary
        .planning_age
        .saturating_sub(primary.purchase_age)
        .max(1);
    let tips_rate = 1.0 / tips_ladder_pv_factor(tips_years, primary.real_rate)?;
    let credit_boost = market_rate - tips_rate;
    let mwr_fair = 1.0;
    let mwr_ann = 1.0 - primary.insurer_load;
    let mwr_pop = market_rate * pv_pop;
    let mwr_buyer = market_rate * pv_buyer;

    let n_years = joint_buyer.mid_year_joint_last.len();
    let unit_spia = real_payout_path_per_dollar(
        n_years,
        market_rate,
        primary.cola_mode,
        primary.inflation_rate,
    );
    let buyer_payout_weights: Vec<f64> = (0..n_years)
        .map(|t| {
            joint_buyer.effective_mid_year_payout_weight(
                t,
                partner.survivor_pct,
                partner.reduction_rule,
            )
        })
        .collect();
    let pop_payout_weights: Vec<f64> = (0..n_years)
        .map(|t| {
            joint_pop.effective_mid_year_payout_weight(
                t,
                partner.survivor_pct,
                partner.reduction_rule,
            )
        })
        .collect();

    let contract = SpiaContractTaxInput {
        real_rate: primary.real_rate,
        risk_aversion: primary.risk_aversion,
        market_payout_rate: market_rate,
        life_expectancy_annuitant: joint_ann.last_survivor_life_expectancy,
        period_certain_years: primary.period_certain_years,
        mid_year_survival: &buyer_payout_weights,
        unit_spia: &unit_spia,
    };
    let tax_ctx = build_portfolio_tax_context(
        primary.balances(),
        primary.marginal_tax_rate,
        primary.embedded_gain_share,
        &contract,
        true,
    );
    let primary_acct = primary.balances().primary_account_type();
    let is_tax_primary = primary_acct == AccountType::Taxable;
    let (primary_factors, after_tax_mwr_buyer) = match primary_acct {
        AccountType::TraditionalIra => (&tax_ctx.trad_spia_net_factors, tax_ctx.mwr_after_tax_trad),
        AccountType::Taxable => (
            &tax_ctx.taxable_spia_net_factors,
            tax_ctx.mwr_after_tax_taxable,
        ),
        AccountType::RothIra => (&tax_ctx.roth_spia_net_factors, tax_ctx.mwr_after_tax_roth),
    };
    let disc_real = 1.0 + primary.real_rate;
    let pc = usize::from(primary.period_certain_years);
    let pv_after_tax_pop: f64 = (0..n_years)
        .map(|t| {
            let pay_prob = if t < pc { 1.0 } else { pop_payout_weights[t] };
            pay_prob * unit_spia[t] * primary_factors[t] * disc_real.powf(-(t as f64 + HALF_YEAR))
        })
        .sum();
    let after_tax_mwr_general_pop = if primary_acct == AccountType::TraditionalIra {
        pv_after_tax_pop / (1.0 - primary.marginal_tax_rate).max(ZERO_BAL_EPS)
    } else {
        pv_after_tax_pop
    };

    let be_real = breakeven_age(
        primary.purchase_age,
        primary.cola_mode,
        primary.inflation_rate,
        primary.real_rate,
        market_rate,
        false,
        n_years,
    );
    let be_pv = breakeven_age(
        primary.purchase_age,
        primary.cola_mode,
        primary.inflation_rate,
        primary.real_rate,
        market_rate,
        true,
        n_years,
    );
    let be_off = (be_pv - f64::from(primary.purchase_age)).max(0.0);
    let be_floor = be_off.floor() as usize;
    let be_frac = be_off - be_floor as f64;
    let s0 = joint_buyer
        .s_joint_last
        .get(be_floor)
        .copied()
        .unwrap_or(0.0);
    let s1 = joint_buyer
        .s_joint_last
        .get(be_floor + 1)
        .copied()
        .unwrap_or(0.0);
    let prob_beat = (1.0 - be_frac) * s0 + be_frac * s1;

    let pricing = SpiaPricing {
        fair_payout_rate_general_pop: fair_pop,
        fair_payout_rate_annuitant: fair_ann,
        market_payout_rate: market_rate,
        annual_initial_income_per_100k: market_rate * UNIT_PREMIUM,
        tips_ladder_payout_rate: tips_rate,
        mortality_credit_rate_boost: credit_boost,
        mortality_credit_annual_dollars: credit_boost * primary.total_wealth(),
        mwr_actuarially_fair: mwr_fair,
        mwr_annuitant: mwr_ann,
        mwr_general_pop: mwr_pop,
        mwr_buyer,
        load_wedge: mwr_ann - mwr_fair,
        adverse_selection_wedge: mwr_pop - mwr_ann,
        health_selection_edge: mwr_buyer - mwr_pop,
        breakeven_real_age: be_real,
        breakeven_pv_age: be_pv,
        prob_beat_breakeven_pv: prob_beat,
        life_expectancy_buyer: joint_buyer.last_survivor_life_expectancy,
        life_expectancy_general_pop: joint_pop.last_survivor_life_expectancy,
        life_expectancy_annuitant: joint_ann.last_survivor_life_expectancy,
        prob_survive_85: joint_buyer.prob_last_survivor_primary_85,
        prob_survive_90: joint_buyer.prob_last_survivor_primary_90,
        prob_survive_95: joint_buyer.prob_last_survivor_primary_95,
        after_tax_mwr_buyer,
        after_tax_mwr_general_pop,
        after_tax_breakeven_pv_age: after_tax_breakeven_pv_age(
            primary.purchase_age,
            primary.marginal_tax_rate,
            primary.real_rate,
            primary_acct,
            &unit_spia,
            primary_factors,
        ),
        exclusion_ratio: if is_tax_primary {
            tax_ctx.exclusion_ratio
        } else {
            0.0
        },
        basis_recovery_years: if is_tax_primary {
            tax_ctx.basis_recovery_years
        } else {
            0
        },
        upfront_tax_rate: if is_tax_primary {
            tax_ctx.taxable_upfront_rate
        } else {
            0.0
        },
        taxable_upfront_rate: tax_ctx.taxable_upfront_rate,
        ltcg_rate: tax_ctx.ltcg_rate,
        tax_summary_note: tax_ctx.tax_summary_note,
    };

    let c_primary = survival_curve_with_anchors(
        primary.purchase_age,
        primary.sex,
        MortalityBasis::GeneralPop,
        primary.health_multiplier,
        anc,
    )?;
    let ss_flows = household_ss_schedule(primary, partner, &joint_buyer);
    let ctx = build_lifecycle_context_custom(
        primary,
        pricing.clone(),
        c_primary,
        joint_buyer.mid_year_joint_last.clone(),
        joint_buyer.last_survivor_death_probs.clone(),
        ss_flows,
        true,
    );

    let wealth = primary.total_wealth();
    let early_bridge = evaluate_early_retirement_bridge(primary, Some(anc))?;
    let optimal = if wealth < MIN_INTERACTIVE_WEALTH {
        OptimalResult {
            optimal_annuity_share: 0.0,
            optimal_reserve_share: 0.0,
            optimal_drawdown_share: 0.0,
            base_reserve_share: 0.0,
            annuity_traditional_dollars: 0.0,
            annuity_taxable_dollars: 0.0,
            annuity_roth_dollars: 0.0,
            liquid_traditional_dollars: primary.traditional_balance,
            liquid_taxable_dollars: primary.taxable_balance,
            liquid_roth_dollars: primary.roth_balance,
            effective_after_tax_mwr: pricing.after_tax_mwr_buyer,
            liquid_equity_weight: 0.6,
            liquid_ce_real_return: primary.real_rate,
            upfront_tax_cost_dollars: 0.0,
            initial_after_tax_spia_income: 0.0,
            initial_after_tax_guaranteed_income: ctx.ss_flows.first().copied().unwrap_or(0.0),
            aew_optimal: 1.0,
            aew_full_spia: 1.0,
            welfare_gain_dollars: 0.0,
            guaranteed_floor_share_at_85: 0.0,
        }
    } else {
        optimize_from_context(ctx.clone(), true, true, input.funding_order).optimal
    };
    let sel_share = input
        .override_annuity_share
        .unwrap_or(optimal.optimal_annuity_share);
    let (selected, income_floor_series) = build_income_floor_series(
        &ctx,
        sel_share,
        input.funding_order,
        &joint_buyer.s_joint_last,
    );

    Ok(CouplesSpiaResult {
        is_joint: true,
        survivor_pct: partner.survivor_pct,
        total_wealth: wealth,
        pricing,
        optimal,
        selected,
        income_floor_series,
        early_bridge,
    })
}
