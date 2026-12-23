//! Full-lifecycle "When Could We Retire?" solver across candidate retirement ages using
//! paired Common Random Numbers (CRN) Monte Carlo simulations, optional optimal-strategy
//! comparison, pre-59.5 bridge coverage, and smooth fractional retirement-age levers.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::EngineError;
use crate::types::{AdoptedStrategies, WithdrawalStrategyMode};

use super::engine::{
    resolve_initial_tax_buckets, run_monte_carlo_retirement,
    shift_adopted_strategies_for_retire_age, DEFAULT_CURRENT_YEAR, DEFAULT_MONTE_CARLO_SEED,
};
use super::guardrails::js_round;
use super::historical::round_fixed;
use super::types::{MonteCarloInput, MonteCarloResult, PlanningLifeEvent};

/// Default paired-CRN simulation count for [`solve_retirement_age`].
pub const DEFAULT_RETIRE_AGE_SIMULATIONS: u32 = 250;

const TARGET_ODDS_85: f64 = 85.0;
const TARGET_ODDS_90: f64 = 90.0;
const TARGET_ODDS_95: f64 = 95.0;
const PENALTY_FREE_AGE: f64 = 59.5;
const EXTRA_SAVINGS_MONTHLY: f64 = 500.0;
const LOWER_SPEND_ANNUAL: f64 = 10_000.0;

const fn default_true() -> bool {
    true
}

/// Request payload for [`solve_retirement_age`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct RetirementAgeSolverInput {
    #[serde(alias = "baseline")]
    pub monte_carlo_base: MonteCarloInput,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_age: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_age: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulations: Option<u32>,
    #[serde(default)]
    pub include_optimal_comparison: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimal_strategies: Option<AdoptedStrategies>,
    #[serde(default = "default_true")]
    pub compute_levers: bool,
}

/// One candidate retirement age evaluation along the full-lifecycle success curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct RetirementAgePoint {
    pub retirement_age: u16,
    pub calendar_year: i32,
    pub success_rate_pct: f64,
    pub median_at_retirement: f64,
    pub p10_at_end: f64,
    pub median_at_end: f64,
    pub pre59_bridge_years_required: f64,
    pub pre59_bridge_years_funded: f64,
    pub median_lifetime_tax: f64,
}

/// Smooth fractional years-earlier impact of three actionable planning levers at the 90% odds threshold.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct RetirementAgeLevers {
    pub extra_savings_500_mo_years_earlier: f64,
    pub lower_spend_10k_yr_years_earlier: f64,
    pub guardrails_years_earlier: f64,
}

/// Complete output of [`solve_retirement_age`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct RetirementAgeSolverResult {
    pub curve: Vec<RetirementAgePoint>,
    pub earliest_age_85_pct: Option<u16>,
    pub earliest_age_90_pct: Option<u16>,
    pub earliest_age_95_pct: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimal_curve: Option<Vec<RetirementAgePoint>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimal_earliest_age_90_pct: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strategy_years_earlier: Option<i32>,
    pub levers: RetirementAgeLevers,
}

fn validate_input(input: &RetirementAgeSolverInput) -> Result<(), EngineError> {
    let mc = &input.monte_carlo_base;
    if !mc.current_age.is_finite() || !(18.0..=95.0).contains(&mc.current_age) {
        return Err(EngineError::out_of_range(
            "monte_carlo_base.current_age",
            mc.current_age,
            18.0,
            95.0,
        ));
    }
    if !mc.life_expectancy_age.is_finite() || !(19.0..=110.0).contains(&mc.life_expectancy_age) {
        return Err(EngineError::out_of_range(
            "monte_carlo_base.life_expectancy_age",
            mc.life_expectancy_age,
            19.0,
            110.0,
        ));
    }
    if mc.life_expectancy_age <= mc.current_age {
        return Err(EngineError::InvalidInput(
            "life_expectancy_age must exceed current_age".into(),
        ));
    }
    if let Some(sims) = input.simulations {
        if !(50..=2_000).contains(&sims) {
            return Err(EngineError::int_out_of_range(
                "simulations",
                i64::from(sims),
                50,
                2_000,
            ));
        }
    }
    if let (Some(lo), Some(hi)) = (input.min_age, input.max_age) {
        if lo > hi {
            return Err(EngineError::InvalidInput(
                "min_age must be less than or equal to max_age".into(),
            ));
        }
    }
    Ok(())
}

/// Resolves candidate retirement age bounds `[min_age, max_age]` clamped to `[start_age, end_age - 1]`.
pub(crate) fn resolve_age_bounds(
    base: &MonteCarloInput,
    min_age: Option<u16>,
    max_age: Option<u16>,
) -> (u16, u16, u16, u16) {
    let start_age = js_round(base.current_age).clamp(18.0, 95.0) as u16;
    let end_age = js_round(base.life_expectancy_age).clamp(f64::from(start_age + 1), 105.0) as u16;
    let max_feasible = end_age.saturating_sub(1).max(start_age);
    let base_ret_age = js_round(base.target_retirement_age)
        .clamp(f64::from(start_age), f64::from(max_feasible)) as u16;

    let resolved_min = min_age
        .unwrap_or_else(|| start_age.max(40).min(base_ret_age).max(start_age))
        .clamp(start_age, max_feasible);
    let resolved_max = max_age
        .unwrap_or_else(|| base_ret_age.max(70).min(max_feasible).max(resolved_min))
        .clamp(resolved_min, max_feasible);
    (start_age, base_ret_age, resolved_min, resolved_max)
}

fn build_candidate_mc(
    base: &MonteCarloInput,
    base_ret_age: u16,
    candidate_ret_age: u16,
    simulations: usize,
    seed: u32,
) -> MonteCarloInput {
    let mut mc = base.clone();
    mc.target_retirement_age = f64::from(candidate_ret_age);
    mc.simulations = Some(simulations);
    mc.seed = Some(seed);
    mc.skip_sensitivity = true;
    mc.skip_series = true;
    mc.skip_simulation = false;
    if let Some(adopted) = mc.adopted_strategies.as_mut() {
        shift_adopted_strategies_for_retire_age(adopted, base_ret_age, candidate_ret_age);
    }
    mc
}

fn annual_event_delta(events: &[PlanningLifeEvent], age: i32) -> f64 {
    let mut sum = 0.0;
    for e in events {
        if !e.enabled || !e.annual_amount.is_finite() || e.annual_amount == 0.0 {
            continue;
        }
        let lo = e.start_age.min(e.end_age);
        let hi = e.start_age.max(e.end_age);
        if age >= lo && age <= hi {
            sum += e.annual_amount;
        }
    }
    sum
}

fn estimate_pre59_bridge(
    base: &MonteCarloInput,
    start_age: u16,
    ret_age: u16,
    res: &MonteCarloResult,
) -> (f64, f64) {
    let required = round_fixed((PENALTY_FREE_AGE - f64::from(ret_age)).max(0.0), 1);
    if required <= 0.0 {
        return (0.0, 0.0);
    }

    let p50_buckets = match res.projected_buckets_at_retirement {
        Some(b) => b.p50,
        None => resolve_initial_tax_buckets(base, 0.15, true),
    };
    let init_buckets = resolve_initial_tax_buckets(base, 0.15, true);
    let years_to_ret = f64::from(ret_age.saturating_sub(start_age));
    let annual_contrib = base.monthly_savings_contribution.max(0.0) * 12.0;
    let annual_roth_contrib = match base.annual_roth_contribution {
        Some(v) => v.max(0.0),
        None => {
            let init_total = init_buckets.total();
            if init_total > 0.0 {
                annual_contrib * (init_buckets.roth / init_total)
            } else {
                0.0
            }
        }
    };
    // Penalty-free pre-59.5 bridge pool: full taxable brokerage + cumulative Roth principal contributions.
    let accessible_roth = (init_buckets.roth + annual_roth_contrib * years_to_ret)
        .min(p50_buckets.roth)
        .max(0.0);
    let accessible_pool = p50_buckets.taxable.max(0.0) + accessible_roth;

    let annual_spend = base.annual_retirement_spend.max(0.0);
    let annual_pension = base.annual_pension_or_other_income.unwrap_or(0.0).max(0.0);
    let events = base.life_events.as_deref().unwrap_or(&[]);

    let first_bridge_age = i32::from(ret_age) + 1;
    let last_bridge_age = 59;
    let annual_need = if first_bridge_age <= last_bridge_age {
        let mut total_need = 0.0;
        let mut count = 0u32;
        for age in first_bridge_age..=last_bridge_age {
            let ev = annual_event_delta(events, age);
            total_need += (annual_spend - annual_pension - ev).max(0.0);
            count += 1;
        }
        total_need / f64::from(count.max(1))
    } else {
        let ev = annual_event_delta(events, 59);
        (annual_spend - annual_pension - ev).max(0.0)
    };

    if annual_need <= 1e-6 {
        return (required, required);
    }
    let funded = round_fixed((accessible_pool / annual_need).clamp(0.0, required), 1);
    (required, funded)
}

fn evaluate_curve(
    base: &MonteCarloInput,
    start_age: u16,
    base_ret_age: u16,
    min_age: u16,
    max_age: u16,
    simulations: usize,
    seed: u32,
) -> Vec<RetirementAgePoint> {
    let current_year = base.current_year.unwrap_or(DEFAULT_CURRENT_YEAR);
    let mut curve = Vec::with_capacity(usize::from(max_age.saturating_sub(min_age) + 1));

    for ret_age in min_age..=max_age {
        let mc = build_candidate_mc(base, base_ret_age, ret_age, simulations, seed);
        let res = run_monte_carlo_retirement(&mc);
        let (bridge_req, bridge_funded) = estimate_pre59_bridge(base, start_age, ret_age, &res);
        curve.push(RetirementAgePoint {
            retirement_age: ret_age,
            calendar_year: current_year + (i32::from(ret_age) - i32::from(start_age)),
            success_rate_pct: res.success_rate_pct,
            median_at_retirement: res.median_at_retirement,
            p10_at_end: res.p10_at_end,
            median_at_end: res.median_at_end,
            pre59_bridge_years_required: bridge_req,
            pre59_bridge_years_funded: bridge_funded,
            median_lifetime_tax: res.tax_summary.map_or(0.0, |t| t.median_total_lifetime_tax),
        });
    }
    curve
}

fn earliest_age_at_threshold(curve: &[RetirementAgePoint], threshold_pct: f64) -> Option<u16> {
    curve
        .iter()
        .find(|pt| pt.success_rate_pct >= threshold_pct - 1e-9)
        .map(|pt| pt.retirement_age)
}

fn interpolated_age_at_threshold(curve: &[RetirementAgePoint], threshold_pct: f64) -> Option<f64> {
    let first = curve.first()?;
    if first.success_rate_pct >= threshold_pct - 1e-9 {
        return Some(f64::from(first.retirement_age));
    }
    for pair in curve.windows(2) {
        let prev = pair[0];
        let curr = pair[1];
        if prev.success_rate_pct < threshold_pct - 1e-9
            && curr.success_rate_pct >= threshold_pct - 1e-9
        {
            let span = curr.success_rate_pct - prev.success_rate_pct;
            let frac = if span > 1e-9 {
                ((threshold_pct - prev.success_rate_pct) / span).clamp(0.0, 1.0)
            } else {
                1.0
            };
            return Some(
                f64::from(prev.retirement_age)
                    + frac * f64::from(curr.retirement_age.saturating_sub(prev.retirement_age)),
            );
        }
    }
    None
}

/// Fast paired-CRN binary search returning `(earliest_integer_age, interpolated_fractional_age)`
/// at which `run_monte_carlo_retirement` reaches `threshold_pct` within `[min_age, max_age]`.
pub(crate) fn find_earliest_threshold_age(
    base: &MonteCarloInput,
    threshold_pct: f64,
    min_age: u16,
    max_age: u16,
    simulations: usize,
) -> (Option<u16>, Option<f64>) {
    if min_age > max_age {
        return (None, None);
    }
    let (_, base_ret_age, _, _) = resolve_age_bounds(base, Some(min_age), Some(max_age));
    let seed = base.seed.unwrap_or(DEFAULT_MONTE_CARLO_SEED);
    let mut cache: BTreeMap<u16, f64> = BTreeMap::new();

    let mut eval = |age: u16| -> f64 {
        if let Some(&cached) = cache.get(&age) {
            return cached;
        }
        let mc = build_candidate_mc(base, base_ret_age, age, simulations, seed);
        let sr = run_monte_carlo_retirement(&mc).success_rate_pct;
        cache.insert(age, sr);
        sr
    };

    if eval(max_age) < threshold_pct - 1e-9 {
        return (None, None);
    }
    if eval(min_age) >= threshold_pct - 1e-9 {
        return (Some(min_age), Some(f64::from(min_age)));
    }

    let mut lo = min_age;
    let mut hi = max_age;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if eval(mid) >= threshold_pct - 1e-9 {
            hi = mid;
        } else {
            lo = mid;
        }
    }

    let sr_lo = eval(lo);
    let sr_hi = eval(hi);
    let span = sr_hi - sr_lo;
    let frac = if span > 1e-9 {
        ((threshold_pct - sr_lo) / span).clamp(0.0, 1.0)
    } else {
        1.0
    };
    (Some(hi), Some(f64::from(lo) + frac))
}

fn lever_years_earlier(
    base_interp: Option<f64>,
    variant: &MonteCarloInput,
    min_age: u16,
    max_age: u16,
    simulations: usize,
) -> f64 {
    let (_, var_interp) =
        find_earliest_threshold_age(variant, TARGET_ODDS_90, min_age, max_age, simulations);
    match (base_interp, var_interp) {
        (Some(b), Some(v)) => round_fixed((b - v).max(0.0), 2),
        (None, Some(v)) => round_fixed((f64::from(max_age) - v).max(0.0), 2),
        _ => 0.0,
    }
}

fn compute_levers(
    base: &MonteCarloInput,
    base_interp: Option<f64>,
    min_age: u16,
    max_age: u16,
    simulations: usize,
) -> RetirementAgeLevers {
    let mut extra_sav = base.clone();
    extra_sav.monthly_savings_contribution =
        extra_sav.monthly_savings_contribution.max(0.0) + EXTRA_SAVINGS_MONTHLY;
    if let Some(tx) = extra_sav.annual_taxable_contribution {
        extra_sav.annual_taxable_contribution = Some(tx.max(0.0) + EXTRA_SAVINGS_MONTHLY * 12.0);
    }
    let extra_savings_500_mo_years_earlier =
        lever_years_earlier(base_interp, &extra_sav, min_age, max_age, simulations);

    let mut lower_spend = base.clone();
    lower_spend.annual_retirement_spend =
        (lower_spend.annual_retirement_spend - LOWER_SPEND_ANNUAL).max(0.0);
    if let Some(ess) = lower_spend.essential_annual_spend {
        lower_spend.essential_annual_spend = Some(ess.min(lower_spend.annual_retirement_spend));
    }
    let lower_spend_10k_yr_years_earlier =
        lever_years_earlier(base_interp, &lower_spend, min_age, max_age, simulations);

    let guardrails_years_earlier =
        if base.withdrawal_strategy == Some(WithdrawalStrategyMode::Guardrails) {
            0.0
        } else {
            let mut gr = base.clone();
            gr.withdrawal_strategy = Some(WithdrawalStrategyMode::Guardrails);
            lever_years_earlier(base_interp, &gr, min_age, max_age, simulations)
        };

    RetirementAgeLevers {
        extra_savings_500_mo_years_earlier,
        lower_spend_10k_yr_years_earlier,
        guardrails_years_earlier,
    }
}

/// Solves "When Could We Retire?" by sweeping candidate retirement ages across full-lifecycle
/// paired-CRN Monte Carlo simulations, computing 85%/90%/95% earliest sustainable ages, optional
/// optimal-strategy comparison, pre-59.5 bridge coverage, and smooth interpolated planning levers.
pub fn solve_retirement_age(
    input: &RetirementAgeSolverInput,
) -> Result<RetirementAgeSolverResult, EngineError> {
    validate_input(input)?;
    let base = &input.monte_carlo_base;
    let sims = input
        .simulations
        .unwrap_or(DEFAULT_RETIRE_AGE_SIMULATIONS)
        .clamp(50, 2_000) as usize;
    let seed = base.seed.unwrap_or(DEFAULT_MONTE_CARLO_SEED);
    let (start_age, base_ret_age, min_age, max_age) =
        resolve_age_bounds(base, input.min_age, input.max_age);

    let curve = evaluate_curve(base, start_age, base_ret_age, min_age, max_age, sims, seed);
    let earliest_age_85_pct = earliest_age_at_threshold(&curve, TARGET_ODDS_85);
    let earliest_age_90_pct = earliest_age_at_threshold(&curve, TARGET_ODDS_90);
    let earliest_age_95_pct = earliest_age_at_threshold(&curve, TARGET_ODDS_95);
    let base_interp_90 = interpolated_age_at_threshold(&curve, TARGET_ODDS_90);

    let (optimal_curve, optimal_earliest_age_90_pct, strategy_years_earlier) =
        if input.include_optimal_comparison {
            if let Some(opt_strat) = input.optimal_strategies.as_ref() {
                let mut opt_base = base.clone();
                opt_base.adopted_strategies = Some(opt_strat.clone());
                let opt_c = evaluate_curve(
                    &opt_base,
                    start_age,
                    base_ret_age,
                    min_age,
                    max_age,
                    sims,
                    seed,
                );
                let opt_90 = earliest_age_at_threshold(&opt_c, TARGET_ODDS_90);
                let delta_yrs = match (earliest_age_90_pct, opt_90) {
                    (Some(b), Some(o)) => Some(i32::from(b) - i32::from(o)),
                    _ => None,
                };
                (Some(opt_c), opt_90, delta_yrs)
            } else {
                (None, None, None)
            }
        } else {
            (None, None, None)
        };

    let levers = if input.compute_levers {
        compute_levers(base, base_interp_90, min_age, max_age, sims)
    } else {
        RetirementAgeLevers::default()
    };

    Ok(RetirementAgeSolverResult {
        curve,
        earliest_age_85_pct,
        earliest_age_90_pct,
        earliest_age_95_pct,
        optimal_curve,
        optimal_earliest_age_90_pct,
        strategy_years_earlier,
        levers,
    })
}
