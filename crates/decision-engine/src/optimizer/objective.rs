//! Goal-differentiated candidate scoring, delta metrics, and series quantile lookups.

use crate::monte_carlo::MonteCarloResult;
use crate::social_security::{spousal_benefit_factor, ss_benefit_factor};

use super::scoring::{CandidateKey, PreparedContext};
use super::types::{JointOptimizationGoal, JointOptimizerDeltas, JointOptimizerInput};

pub(super) fn spousal_top_up_mo(
    own_pia: f64,
    own_claim: u16,
    other_pia: f64,
    other_claim: u16,
    own_minus_other: i32,
) -> f64 {
    let half_other = 0.5 * other_pia;
    if own_claim <= 67 {
        let excess = (half_other - own_pia).max(0.0);
        if excess <= 0.0 {
            return 0.0;
        }
        let start = i32::from(own_claim)
            .max(i32::from(other_claim) + own_minus_other)
            .clamp(62, 70) as u32;
        excess * spousal_benefit_factor(start)
    } else {
        (half_other - own_pia * ss_benefit_factor(u32::from(own_claim))).max(0.0)
    }
}

pub(super) fn series_p10_at_age(res: &MonteCarloResult, target_age: i32) -> f64 {
    if res.series.is_empty() {
        return res.p10_at_end;
    }
    if let Some(pt) = res.series.iter().find(|p| p.age == target_age) {
        pt.p10
    } else if target_age < res.series[0].age {
        res.series[0].p10
    } else {
        res.series.last().map_or(res.p10_at_end, |p| p.p10)
    }
}

pub(super) fn series_median_at_age(res: &MonteCarloResult, target_age: i32) -> f64 {
    if res.series.is_empty() {
        return res.median_at_end;
    }
    if let Some(pt) = res.series.iter().find(|p| p.age == target_age) {
        pt.p50
    } else if target_age < res.series[0].age {
        res.series[0].p50
    } else {
        res.series.last().map_or(res.median_at_end, |p| p.p50)
    }
}

pub(super) fn total_lifetime_tax(res: &MonteCarloResult) -> f64 {
    res.tax_summary.map_or(0.0, |t| t.median_total_lifetime_tax)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_deltas(
    ctx: &PreparedContext,
    key: CandidateKey,
    cand: &MonteCarloResult,
    cand_pv_tax: f64,
    baseline: &MonteCarloResult,
    base_pv_tax: f64,
    input: &JointOptimizerInput,
) -> JointOptimizerDeltas {
    let p10_85_cand = series_p10_at_age(cand, 85);
    let p10_85_base = series_p10_at_age(baseline, 85);
    let p50_90_cand = series_median_at_age(cand, 90);
    let p50_90_base = series_median_at_age(baseline, 90);
    let pv_working_tax = ctx.pv_working_tax_delta(key);
    let tax_saved = base_pv_tax - cand_pv_tax - pv_working_tax;
    let floor_mo = ctx.guaranteed_monthly_floor_at_70(key, cand, input);
    let spend = ctx.base_mc.annual_retirement_spend.max(1.0);
    let floor_pct = ((floor_mo * 12.0 / spend) * 1000.0).round() / 10.0;
    let fi_age_delta_years = match (cand.projected_fi_age_p50, baseline.projected_fi_age_p50) {
        (Some(c), Some(b)) => Some(c - b),
        _ => None,
    };

    JointOptimizerDeltas {
        success_rate_delta_pct: ((cand.success_rate_pct - baseline.success_rate_pct) * 10.0)
            .round()
            / 10.0,
        p10_at_85_delta: p10_85_cand - p10_85_base,
        p10_end_delta: cand.p10_at_end - baseline.p10_at_end,
        median_at_90_delta: p50_90_cand - p50_90_base,
        p50_end_delta: cand.median_at_end - baseline.median_at_end,
        lifetime_tax_saved: tax_saved,
        guaranteed_monthly_floor_at_70: floor_mo,
        guaranteed_floor_pct_of_spend: floor_pct,
        fi_age_delta_years,
    }
}

/// Dimensionless, goal-differentiated composite score for ranking strategies.
#[allow(clippy::too_many_arguments)]
pub(super) fn score_candidate(
    goal: JointOptimizationGoal,
    key: CandidateKey,
    cand: &MonteCarloResult,
    baseline: &MonteCarloResult,
    base_pv_tax: f64,
    end_growth_factor: f64,
    deltas: &JointOptimizerDeltas,
    annual_spend: f64,
    invested_assets: f64,
) -> f64 {
    let scale = baseline
        .median_at_end
        .max(baseline.median_at_retirement)
        .max(invested_assets)
        .max(annual_spend * 15.0)
        .max(100_000.0);

    let sr = cand.success_rate_pct;
    let p10_85 = (series_p10_at_age(cand, 85) / scale) * 100.0;
    let p10_end = (cand.p10_at_end / scale) * 100.0;
    let p50_90 = (series_median_at_age(cand, 90) / scale) * 100.0;
    let p50_end = (cand.median_at_end / scale) * 100.0;
    let tax_saved = ((deltas.lifetime_tax_saved * end_growth_factor) / scale) * 100.0;
    let floor_cap = deltas.guaranteed_floor_pct_of_spend.min(150.0);
    let spia_share = key.spia_share();

    match goal {
        JointOptimizationGoal::HighestOdds => {
            4.0 * sr
                + 1.2 * p10_end
                + 0.8 * p10_85
                + 0.15 * floor_cap
                + 0.10 * tax_saved
                + 0.05 * p50_end
        }
        JointOptimizationGoal::Balanced => {
            // Diminishing marginal utility of odds above 92% plus a certainty-equivalent
            // liquidity hurdle on irreversible annuitization so tiny simulation noise never
            // trades millions in wealth or tough-market liquidity for an immaterial odds blip.
            let sr_util = sr.min(92.0) + 0.35 * (sr - 92.0).max(0.0);
            let spia_liquidity_hurdle = 4.5 * spia_share;
            let spia_p10_drag = if spia_share > 0.0 && deltas.p10_end_delta < 0.0 {
                (-deltas.p10_end_delta / scale) * 50.0
            } else {
                0.0
            };
            2.0 * sr_util + 0.90 * p10_end + 0.45 * p10_85 + 0.75 * tax_saved + 0.70 * p50_end
                - spia_liquidity_hurdle
                - spia_p10_drag
        }
        JointOptimizationGoal::TaxEfficiency => {
            let sr_floor = baseline.success_rate_pct.min(88.0);
            let shortfall_penalty = (sr_floor - sr).max(0.0) * 4.0;
            let tax_scale = base_pv_tax.max(annual_spend * 2.0).max(25_000.0);
            let tax_saved_pct = (deltas.lifetime_tax_saved / tax_scale) * 100.0;
            2.8 * tax_saved_pct + 0.80 * p50_end + 0.35 * p10_end + 0.40 * sr
                - shortfall_penalty
                - 3.0 * spia_share
        }
        JointOptimizationGoal::EarlyRetirement => {
            let ret_wealth = (cand.median_at_retirement / scale) * 100.0;
            let fi_bonus = deltas
                .fi_age_delta_years
                .map_or(0.0, |d| (-f64::from(d)) * 3.0);
            3.2 * sr + 1.0 * p10_end + 0.7 * p10_85 + 0.5 * ret_wealth + 0.4 * tax_saved + fi_bonus
                - 3.0 * spia_share
        }
        JointOptimizationGoal::MaxLegacy => {
            let sr_floor = baseline.success_rate_pct.min(85.0);
            let shortfall_penalty = (sr_floor - sr).max(0.0) * 3.5;
            1.6 * p50_end + 0.50 * p50_90 + 0.70 * tax_saved + 0.25 * sr + 0.10 * p10_end
                - shortfall_penalty
        }
    }
}
