//! Orchestration for the Social Security Claiming & Bridge Lab:
//! cumulative series, break-even analysis, bridge costs, age grid, and optimal claiming search.

use super::lab_eval::MortalityCtx;
use super::lab_types::{
    validate_lab_input, BridgeFundingMode, CumulativeSsPoint, SocialSecurityLabInput,
    SocialSecurityLabResult, SsAgeGridEntry,
};
use super::{
    resolve_anchors, ss_benefit_factor, CUM_SERIES_END_AGE, HALF_YEAR, SS_EARLY_AGE, SS_FRA_AGE,
    SS_MAX_DELAY_AGE,
};
use crate::error::EngineError;
use crate::mortality::{
    joint_survival_curve_with_anchors, survival_curve_with_anchors, MIN_TABLE_AGE,
};
use crate::types::{FilingStatus, MortalityAnchors, MortalityBasis};

const KEY_COUPLE_GRID_AGES: [u16; 4] = [62, 65, 67, 70];

fn compute_cumulative_and_breakeven(
    ctx: &MortalityCtx,
    input: &SocialSecurityLabInput,
    filing: FilingStatus,
) -> (Vec<CumulativeSsPoint>, Option<f64>) {
    let sel_c1 = input.primary_claim_age;
    let sel_c2 = input.partner.as_ref().map(|p| p.claim_age);
    let base_c2 = input.partner.as_ref().map(|_| SS_EARLY_AGE);
    let fra_c2 = input.partner.as_ref().map(|_| SS_FRA_AGE);

    let start_p = ctx.eval_start_primary_age().min(SS_EARLY_AGE);
    let end_p = ctx.terminal_primary_age().max(CUM_SERIES_END_AGE);
    let (mut cum_62, mut cum_67, mut cum_sel) = (0.0, 0.0, 0.0);
    let mut series = Vec::with_capacity(usize::from(CUM_SERIES_END_AGE - SS_EARLY_AGE) + 1);
    let mut saw_deficit = false;
    let mut breakeven: Option<f64> = None;

    for age in start_p..=end_p {
        if (SS_EARLY_AGE..=CUM_SERIES_END_AGE).contains(&age) {
            series.push(CumulativeSsPoint {
                age,
                claim_62: cum_62,
                claim_67: cum_67,
                selected: cum_sel,
            });
        }
        let prev_diff = cum_sel - cum_62;
        if prev_diff < -1e-6 {
            saw_deficit = true;
        }
        if age == end_p {
            break;
        }
        cum_62 += ctx.alive_annual_after_tax(age, SS_EARLY_AGE, base_c2, input, filing);
        cum_67 += ctx.alive_annual_after_tax(age, SS_FRA_AGE, fra_c2, input, filing);
        cum_sel += ctx.alive_annual_after_tax(age, sel_c1, sel_c2, input, filing);

        let next_diff = cum_sel - cum_62;
        if saw_deficit && breakeven.is_none() && prev_diff < 0.0 && next_diff >= 0.0 {
            let step = next_diff - prev_diff;
            let frac = if step > 0.0 { -prev_diff / step } else { 0.0 };
            breakeven = Some(f64::from(age) + frac);
        }
    }
    (series, breakeven)
}

fn compute_bridge_costs(
    ctx: &MortalityCtx,
    input: &SocialSecurityLabInput,
    filing: FilingStatus,
) -> (f64, f64, u16) {
    let sel_c1 = input.primary_claim_age;
    let sel_c2 = input.partner.as_ref().map(|p| p.claim_age);
    let retire_p = input.target_retirement_age;
    let full_claim_p = match ctx {
        MortalityCtx::Single(_) => sel_c1,
        MortalityCtx::Couple { age_diff, .. } => {
            let p_at_partner_claim =
                (i32::from(sel_c2.unwrap_or(SS_FRA_AGE)) - age_diff).max(0) as u16;
            sel_c1.max(p_at_partner_claim)
        }
    };
    let steady = ctx.alive_annual_after_tax(full_claim_p, sel_c1, sel_c2, input, filing);
    if retire_p >= full_claim_p || steady <= 0.0 {
        return (0.0, 0.0, 0);
    }
    let bridge_years = full_claim_p - retire_p;
    let (disc_tips, disc_port) = (1.0 + input.real_rate, 1.0 + input.portfolio_real_return);
    let (mut cost_tips, mut cost_port) = (0.0, 0.0);
    for k in 0..usize::from(bridge_years) {
        let p_age = retire_p + k as u16;
        let actual = ctx.alive_annual_after_tax(p_age, sel_c1, sel_c2, input, filing);
        let gap = (steady - actual).max(0.0);
        let exp = -(k as f64 + HALF_YEAR);
        cost_tips += gap * disc_tips.powf(exp);
        cost_port += gap * disc_port.powf(exp);
    }
    (cost_tips, cost_port, bridge_years)
}

fn build_age_grid_and_optimum(
    ctx: &MortalityCtx,
    input: &SocialSecurityLabInput,
    filing: FilingStatus,
    base62_pv: f64,
    is_couple: bool,
) -> (u16, Option<u16>, f64, Vec<SsAgeGridEntry>) {
    let mut opt_c1 = SS_EARLY_AGE;
    let mut opt_c2 = is_couple.then_some(SS_EARLY_AGE);
    let mut opt_pv = f64::NEG_INFINITY;
    let mut age_grid = Vec::new();

    if is_couple {
        for c1 in SS_EARLY_AGE..=SS_MAX_DELAY_AGE {
            for c2 in SS_EARLY_AGE..=SS_MAX_DELAY_AGE {
                let ev = ctx.eval_strategy(c1, Some(c2), input, filing);
                if ev.pv_net > opt_pv {
                    opt_pv = ev.pv_net;
                    opt_c1 = c1;
                    opt_c2 = Some(c2);
                }
                if KEY_COUPLE_GRID_AGES.contains(&c1) && KEY_COUPLE_GRID_AGES.contains(&c2) {
                    age_grid.push(SsAgeGridEntry {
                        primary_claim_age: c1,
                        partner_claim_age: Some(c2),
                        combined_monthly_benefit: ev.primary_monthly + ev.partner_monthly,
                        survivor_monthly_benefit: ev.survivor_monthly,
                        expected_pv: ev.pv_net,
                        pv_gain_vs_62: ev.pv_net - base62_pv,
                        is_optimal: false,
                    });
                }
            }
        }
        let mut best_idx = 0usize;
        let mut best_grid_pv = f64::NEG_INFINITY;
        for (idx, cell) in age_grid.iter().enumerate() {
            if cell.expected_pv > best_grid_pv {
                best_grid_pv = cell.expected_pv;
                best_idx = idx;
            }
        }
        if let Some(cell) = age_grid.get_mut(best_idx) {
            cell.is_optimal = true;
        }
    } else {
        for c1 in SS_EARLY_AGE..=SS_MAX_DELAY_AGE {
            let ev = ctx.eval_strategy(c1, None, input, filing);
            if ev.pv_net > opt_pv {
                opt_pv = ev.pv_net;
                opt_c1 = c1;
            }
            age_grid.push(SsAgeGridEntry {
                primary_claim_age: c1,
                partner_claim_age: None,
                combined_monthly_benefit: ev.primary_monthly,
                survivor_monthly_benefit: ev.survivor_monthly,
                expected_pv: ev.pv_net,
                pv_gain_vs_62: ev.pv_net - base62_pv,
                is_optimal: false,
            });
        }
        if let Some(cell) = age_grid.iter_mut().find(|e| e.primary_claim_age == opt_c1) {
            cell.is_optimal = true;
        }
    }

    (opt_c1, opt_c2, opt_pv, age_grid)
}

/// Evaluate the full Social Security Claiming & Bridge Lab for Single or Couples households.
pub fn evaluate_social_security_lab(
    input: &SocialSecurityLabInput,
    anchors: Option<&MortalityAnchors>,
) -> Result<SocialSecurityLabResult, EngineError> {
    validate_lab_input(input)?;
    let anchors = resolve_anchors(anchors)?;
    let is_couple = input.partner.is_some();
    let filing = input.filing_status.unwrap_or(if is_couple {
        FilingStatus::Mfj
    } else {
        FilingStatus::Single
    });

    let ctx = match &input.partner {
        None => MortalityCtx::Single(survival_curve_with_anchors(
            SS_EARLY_AGE,
            input.primary_sex,
            MortalityBasis::GeneralPop,
            input.primary_health_multiplier,
            &anchors,
        )?),
        Some(p) => {
            let raw_diff = i32::from(p.current_age) - i32::from(input.current_age);
            let min_age = i32::from(MIN_TABLE_AGE);
            let early = i32::from(SS_EARLY_AGE);
            let (eval_p, eval_s) = if raw_diff >= 0 {
                (
                    (early - raw_diff).clamp(min_age, early) as u16,
                    SS_EARLY_AGE,
                )
            } else {
                (
                    SS_EARLY_AGE,
                    (early + raw_diff).clamp(min_age, early) as u16,
                )
            };
            let joint = joint_survival_curve_with_anchors(
                eval_p,
                input.primary_sex,
                input.primary_health_multiplier,
                eval_s,
                p.sex,
                p.health_multiplier,
                MortalityBasis::GeneralPop,
                &anchors,
            )?;
            MortalityCtx::Couple {
                joint: Box::new(joint),
                partner_pia: p.pia_monthly,
                age_diff: i32::from(eval_s) - i32::from(eval_p),
            }
        }
    };

    let sel_c2 = input.partner.as_ref().map(|p| p.claim_age);
    let base62 = ctx.eval_strategy(
        SS_EARLY_AGE,
        is_couple.then_some(SS_EARLY_AGE),
        input,
        filing,
    );
    let base67 = ctx.eval_strategy(SS_FRA_AGE, is_couple.then_some(SS_FRA_AGE), input, filing);
    let selected = ctx.eval_strategy(input.primary_claim_age, sel_c2, input, filing);

    let (opt_c1, opt_c2, opt_pv, age_grid) =
        build_age_grid_and_optimum(&ctx, input, filing, base62.pv_net, is_couple);
    let (cumulative_series, breakeven_age_vs_62) =
        compute_cumulative_and_breakeven(&ctx, input, filing);
    let prob_survive_breakeven = breakeven_age_vs_62.map(|age| ctx.survival_at_primary_age(age));
    let (bridge_cost_treasury_ladder, bridge_cost_portfolio, bridge_years) =
        compute_bridge_costs(&ctx, input, filing);
    let bridge_cost_needed = match input.bridge_funding_mode {
        BridgeFundingMode::TreasuryLadder => bridge_cost_treasury_ladder,
        BridgeFundingMode::Portfolio => bridge_cost_portfolio,
    };
    let effective_ss_tax_rate = if selected.pv_gross > 0.0 {
        (1.0 - selected.pv_net / selected.pv_gross).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Ok(SocialSecurityLabResult {
        is_couple,
        selected_primary_age: input.primary_claim_age,
        selected_partner_age: sel_c2,
        primary_benefit_factor: ss_benefit_factor(u32::from(input.primary_claim_age)),
        partner_benefit_factor: sel_c2.map(|a| ss_benefit_factor(u32::from(a))),
        primary_monthly_benefit: selected.primary_monthly,
        partner_monthly_benefit: selected.partner_monthly,
        spousal_top_up_monthly: selected.spousal_top_up,
        optimal_primary_age: opt_c1,
        optimal_partner_age: opt_c2,
        optimal_expected_pv: opt_pv,
        optimal_pv_gain_vs_62: opt_pv - base62.pv_net,
        selected_expected_pv: selected.pv_net,
        baseline_62_expected_pv: base62.pv_net,
        baseline_67_expected_pv: base67.pv_net,
        pv_gain_vs_62: selected.pv_net - base62.pv_net,
        pv_gain_vs_67: selected.pv_net - base67.pv_net,
        breakeven_age_vs_62,
        prob_survive_breakeven,
        survivor_monthly_benefit: selected.survivor_monthly,
        survivor_monthly_gain_vs_62: selected.survivor_monthly - base62.survivor_monthly,
        bridge_cost_needed,
        bridge_cost_treasury_ladder,
        bridge_cost_portfolio,
        bridge_years,
        effective_ss_tax_rate,
        cumulative_series,
        age_grid,
    })
}
