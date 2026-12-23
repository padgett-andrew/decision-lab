//! Wire contracts, defaults, and validation for the Joint Multi-Lever Optimizer.

use serde::{Deserialize, Serialize};

use crate::error::EngineError;
use crate::monte_carlo::{MonteCarloInput, MonteCarloResult};
use crate::mortality::{MAX_HEALTH_MULT, MAX_PERIOD_CERTAIN, MIN_HEALTH_MULT};
use crate::types::{AdoptedStrategies, ColaMode, FundingOrder, Sex};

/// Default Stage 1 fast-screening simulation count (paired CRN).
pub const DEFAULT_SCREEN_SIMULATIONS: usize = 400;
/// Default Stage 2 full-precision finalist verification simulation count (paired CRN).
pub const DEFAULT_VERIFY_SIMULATIONS: usize = 1_000;
/// Default maximum portfolio share allocated to a lifetime annuity.
pub const DEFAULT_MAX_ANNUITY_SHARE: f64 = 0.40;
/// Maximum allowed portfolio share allocated to a lifetime annuity in the optimizer.
pub const HARD_MAX_ANNUITY_SHARE: f64 = 0.60;
/// Candidate federal ordinary tax bracket ceilings (%) swept for Roth conversion ladders.
pub const ROTH_BRACKET_CANDIDATES: [u16; 5] = [0, 12, 22, 24, 32];
/// Candidate workplace 401(k) Roth share percentages swept for the ContributionMix lever.
pub const CONTRIBUTION_MIX_ROTH_CANDIDATES: [u16; 5] = [0, 25, 50, 75, 100];

fn default_true() -> bool {
    true
}
fn default_max_annuity_share() -> f64 {
    DEFAULT_MAX_ANNUITY_SHARE
}
fn default_health_multiplier() -> f64 {
    1.0
}
fn default_spia_survivor_pct() -> f64 {
    0.75
}
fn default_spia_insurer_load() -> f64 {
    0.05
}

/// Optimization objective matching `/wealth?tab=decisions&lab=joint` (`Optimize For`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum JointOptimizationGoal {
    HighestOdds,
    #[default]
    Balanced,
    TaxEfficiency,
    EarlyRetirement,
    MaxLegacy,
}

/// Strategy lever identifier for incremental leave-one-out attribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum JointLeverId {
    SocialSecurity,
    RothConversion,
    Spia,
    ContributionMix,
}

/// Input specification for [`super::optimize_joint_strategy`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct JointOptimizerInput {
    #[serde(alias = "baseline")]
    pub monte_carlo_base: MonteCarloInput,
    #[serde(default)]
    pub goal: JointOptimizationGoal,
    #[serde(default = "default_true")]
    pub include_social_security: bool,
    #[serde(default = "default_true")]
    pub include_roth_conversion: bool,
    #[serde(default = "default_true")]
    pub include_spia: bool,
    /// Enable the 4th lever sweeping workplace 401(k) Pre-Tax vs. Roth contribution share
    /// with after-tax contribution parity (default `false` for backward compatibility).
    #[serde(default)]
    pub include_contribution_mix: bool,
    #[serde(default)]
    pub annual_workplace_401k_total: f64,
    #[serde(default)]
    pub annual_income_gross: f64,
    #[serde(default)]
    pub current_401k_roth_share_pct: f64,
    #[serde(default = "default_max_annuity_share", alias = "maxSpiaShare")]
    pub max_annuity_share: f64,
    #[serde(default = "default_true")]
    pub avoid_irmaa_cliff: bool,
    #[serde(default)]
    pub use_guardrails: bool,
    #[serde(default)]
    pub future_tax_hike_multiplier: Option<f64>,
    #[serde(default)]
    pub future_tax_rate_shift: Option<f64>,
    #[serde(default)]
    pub primary_pia_monthly: f64,
    #[serde(default)]
    pub partner_pia_monthly: f64,
    #[serde(default)]
    pub primary_sex: Sex,
    #[serde(default)]
    pub partner_sex: Sex,
    #[serde(default = "default_health_multiplier")]
    pub primary_health_multiplier: f64,
    #[serde(default = "default_health_multiplier")]
    pub partner_health_multiplier: f64,
    #[serde(default)]
    pub spia_cola_mode: ColaMode,
    #[serde(default = "default_spia_survivor_pct")]
    pub spia_survivor_pct: f64,
    #[serde(default = "default_spia_insurer_load")]
    pub spia_insurer_load: f64,
    #[serde(default)]
    pub spia_period_certain_years: u16,
    #[serde(default)]
    pub spia_funding_order: FundingOrder,
    #[serde(default)]
    pub spia_purchase_age: Option<u16>,
    #[serde(default = "default_true")]
    pub roth_pay_tax_from_taxable: bool,
    #[serde(default)]
    pub roth_start_age: Option<u16>,
    #[serde(default)]
    pub roth_end_age: Option<u16>,
    #[serde(default)]
    pub simulations: Option<u32>,
}

/// Core performance deltas comparing a candidate strategy against the unoptimized baseline.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct JointOptimizerDeltas {
    pub success_rate_delta_pct: f64,
    pub p10_at_85_delta: f64,
    pub p10_end_delta: f64,
    pub median_at_90_delta: f64,
    pub p50_end_delta: f64,
    pub lifetime_tax_saved: f64,
    pub guaranteed_monthly_floor_at_70: f64,
    pub guaranteed_floor_pct_of_spend: f64,
    pub fi_age_delta_years: Option<i32>,
}

/// Ranked candidate strategy returned among the top-5 verified combinations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct JointOptimizerCandidate {
    pub label: String,
    pub score: f64,
    pub adopted_strategies: AdoptedStrategies,
    pub success_rate_pct: f64,
    pub p10_at_85: f64,
    pub p10_at_end: f64,
    pub median_at_90: f64,
    pub median_at_end: f64,
    pub lifetime_total_tax: f64,
    pub deltas: JointOptimizerDeltas,
}

/// Incremental attribution row for one lever (`Social Security`, `Roth Ladder`, `Lifetime Annuity`, `401(k) Contribution Mix`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct JointLeverAttribution {
    pub lever: JointLeverId,
    pub label: String,
    pub included: bool,
    pub active: bool,
    pub recommended_setting: String,
    pub success_rate_delta_pct: f64,
    pub lifetime_tax_saved: f64,
    pub p10_at_85_delta: f64,
    pub median_at_90_delta: f64,
    pub guaranteed_floor_monthly_delta: f64,
    pub primary_impact_summary: String,
}

/// Single age point for `CombinedStrategyPathChart` (`retirement_age..=95`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct JointComparisonPoint {
    pub age: u16,
    pub baseline_median: f64,
    pub baseline_tough: f64,
    pub combined_median: f64,
    pub combined_tough: f64,
}

/// Complete Joint Multi-Lever Optimizer output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct JointOptimizerResult {
    pub goal: JointOptimizationGoal,
    pub baseline: MonteCarloResult,
    pub optimal: MonteCarloResult,
    pub adopted_strategies: AdoptedStrategies,
    pub ranked_candidates: Vec<JointOptimizerCandidate>,
    pub lever_breakdown: Vec<JointLeverAttribution>,
    pub deltas: JointOptimizerDeltas,
    pub comparison_series: Vec<JointComparisonPoint>,
    /// True when the top candidate separates from the runner-up by less than a practical hurdle.
    #[serde(default)]
    pub is_close_call: bool,
    /// Relative score separation (%) between the #1 winner and #2 runner-up candidate.
    #[serde(default)]
    pub runner_up_gap_pct: f64,
    /// Earliest retirement age reaching 90% full-lifecycle odds under the baseline plan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub earliest_retirement_age_baseline: Option<u16>,
    /// Earliest retirement age reaching 90% full-lifecycle odds under the optimal combined plan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub earliest_retirement_age_optimal: Option<u16>,
}

fn check_bound(name: &'static str, val: f64, min: f64, max: f64) -> Result<(), EngineError> {
    if !val.is_finite() || !(min..=max).contains(&val) {
        return Err(EngineError::out_of_range(name, val, min, max));
    }
    Ok(())
}

pub(super) fn validate_optimizer_input(input: &JointOptimizerInput) -> Result<(), EngineError> {
    let mc = &input.monte_carlo_base;
    check_bound("monte_carlo_base.current_age", mc.current_age, 18.0, 95.0)?;
    check_bound(
        "monte_carlo_base.target_retirement_age",
        mc.target_retirement_age,
        18.0,
        95.0,
    )?;
    check_bound(
        "monte_carlo_base.life_expectancy_age",
        mc.life_expectancy_age,
        19.0,
        110.0,
    )?;
    if mc.life_expectancy_age <= mc.current_age {
        return Err(EngineError::InvalidInput(
            "life_expectancy_age must exceed current_age".into(),
        ));
    }
    check_bound("max_annuity_share", input.max_annuity_share, 0.0, 1.0)?;
    check_bound(
        "annual_workplace_401k_total",
        input.annual_workplace_401k_total,
        0.0,
        500_000.0,
    )?;
    check_bound(
        "annual_income_gross",
        input.annual_income_gross,
        0.0,
        20_000_000.0,
    )?;
    check_bound(
        "current_401k_roth_share_pct",
        input.current_401k_roth_share_pct,
        0.0,
        100.0,
    )?;
    check_bound(
        "primary_pia_monthly",
        input.primary_pia_monthly,
        0.0,
        20_000.0,
    )?;
    check_bound(
        "partner_pia_monthly",
        input.partner_pia_monthly,
        0.0,
        20_000.0,
    )?;
    check_bound(
        "primary_health_multiplier",
        input.primary_health_multiplier,
        MIN_HEALTH_MULT,
        MAX_HEALTH_MULT,
    )?;
    check_bound(
        "partner_health_multiplier",
        input.partner_health_multiplier,
        MIN_HEALTH_MULT,
        MAX_HEALTH_MULT,
    )?;
    check_bound("spia_survivor_pct", input.spia_survivor_pct, 0.0, 1.0)?;
    check_bound("spia_insurer_load", input.spia_insurer_load, 0.0, 0.25)?;
    if input.spia_period_certain_years > MAX_PERIOD_CERTAIN {
        return Err(EngineError::int_out_of_range(
            "spia_period_certain_years",
            i64::from(input.spia_period_certain_years),
            0,
            i64::from(MAX_PERIOD_CERTAIN),
        ));
    }
    if let Some(m) = input.future_tax_hike_multiplier {
        check_bound("future_tax_hike_multiplier", m, 0.50, 2.0)?;
    }
    if let Some(s) = input.future_tax_rate_shift {
        check_bound("future_tax_rate_shift", s, -0.10, 0.25)?;
    }
    if let Some(sims) = input.simulations {
        if !(50..=5_000).contains(&sims) {
            return Err(EngineError::int_out_of_range(
                "simulations",
                i64::from(sims),
                50,
                5_000,
            ));
        }
    }
    Ok(())
}
