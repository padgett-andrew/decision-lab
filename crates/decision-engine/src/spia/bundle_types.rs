//! Strict `snake_case` JSON Schema wire structs for Study 03 (`decision-lab-spia.json`).
//! Every object carries `#[serde(deny_unknown_fields)]` for `Ajv2020({ strict: true })` parity.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::spia::product_landscape::ProductLandscapeSection;
use crate::spia::validation::SpiaValidationSection;
use crate::types::{AccountType, ColaMode, MortalityAnchors, Sex, StrategyId};

pub const SPIA_SCHEMA_VERSION: &str = "1.0.0";
pub const SPIA_SCHEMA_ID: &str =
    "https://apadgett.com/schemas/decision-lab/spia-annuities.v1.schema.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum SpiaStudySlug {
    #[serde(rename = "spia_annuities")]
    SpiaAnnuities,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum SpiaSchemaVersion {
    #[serde(rename = "1.0.0")]
    V1,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SpiaCitationEntry {
    pub id: String,
    pub short: String,
    pub full: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SpiaMethodology {
    pub mortality_model: String,
    pub pricing_model: String,
    pub mwr_decomposition: String,
    pub social_security_model: String,
    pub utility_model: String,
    pub tax_model: String,
    pub validation_model: String,
}

/// Compact 5-year mortality anchor table (`snake_case` matching `spia-annuities.v1.schema.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "schema", schemars(rename = "MortalityAnchors"))]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct MortalityAnchorsBundle {
    pub source_label: String,
    pub terminal_age: u16,
    pub anchor_ages: Vec<u16>,
    pub male_qx: Vec<f64>,
    pub female_qx: Vec<f64>,
    pub annuitant_male_qx: Vec<f64>,
    pub annuitant_female_qx: Vec<f64>,
}

impl From<&MortalityAnchors> for MortalityAnchorsBundle {
    fn from(a: &MortalityAnchors) -> Self {
        Self {
            source_label: a.source_label.clone(),
            terminal_age: a.terminal_age,
            anchor_ages: a.anchor_ages.clone(),
            male_qx: a.male_qx.clone(),
            female_qx: a.female_qx.clone(),
            annuitant_male_qx: a.annuitant_male_qx.clone(),
            annuitant_female_qx: a.annuitant_female_qx.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SpiaBundleMeta {
    pub study_slug: SpiaStudySlug,
    pub title: String,
    pub subtitle: String,
    pub domain: String,
    pub schema_version: SpiaSchemaVersion,
    pub generated_utc: String,
    pub methodology: SpiaMethodology,
    pub mortality_table_anchors: MortalityAnchorsBundle,
    pub methodology_citation_ids: Vec<String>,
    pub citations: Vec<SpiaCitationEntry>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SpiaPresetParametersBundle {
    pub purchase_age: u16,
    pub sex: Sex,
    pub wealth: i64,
    pub traditional_balance: i64,
    pub taxable_balance: i64,
    pub roth_balance: i64,
    pub target_annual_spending: i64,
    pub ss_annual_real: i64,
    pub ss_start_age: u16,
    pub real_rate: f64,
    pub inflation_rate: f64,
    pub insurer_load: f64,
    pub cola_mode: ColaMode,
    pub period_certain_years: u16,
    pub health_multiplier: f64,
    pub risk_aversion: f64,
    pub bequest_strength: f64,
    pub ltc_shock_prob: f64,
    pub ltc_shock_cost: i64,
    pub planning_age: u16,
    pub marginal_tax_rate: f64,
    pub embedded_gain_share: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SpiaPricingSummaryBundle {
    pub fair_payout_rate_general_pop: f64,
    pub fair_payout_rate_annuitant: f64,
    pub market_payout_rate: f64,
    pub annual_initial_income_per_100k: f64,
    pub tips_ladder_payout_rate: f64,
    pub mortality_credit_rate_boost: f64,
    pub mortality_credit_annual_dollars: i64,
    pub mwr_actuarially_fair: f64,
    pub mwr_annuitant: f64,
    pub mwr_general_pop: f64,
    pub mwr_buyer: f64,
    pub load_wedge: f64,
    pub adverse_selection_wedge: f64,
    pub health_selection_edge: f64,
    pub breakeven_real_age: f64,
    pub breakeven_pv_age: f64,
    pub prob_beat_breakeven_pv: f64,
    pub life_expectancy_buyer: f64,
    pub life_expectancy_general_pop: f64,
    pub life_expectancy_annuitant: f64,
    pub prob_survive_85: f64,
    pub prob_survive_90: f64,
    pub prob_survive_95: f64,
    pub after_tax_mwr_buyer: f64,
    pub exclusion_ratio: f64,
    pub basis_recovery_years: u16,
    pub upfront_tax_rate: f64,
    pub ltcg_rate: f64,
    pub tax_summary_note: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct OptimalAnnuitizationSummaryBundle {
    pub optimal_annuity_share: f64,
    pub optimal_reserve_share: f64,
    pub optimal_drawdown_share: f64,
    pub annuity_traditional_dollars: i64,
    pub annuity_taxable_dollars: i64,
    pub annuity_roth_dollars: i64,
    pub effective_after_tax_mwr: f64,
    pub liquid_equity_weight: f64,
    pub liquid_ce_real_return: f64,
    pub upfront_tax_cost_dollars: i64,
    pub initial_after_tax_spia_income: i64,
    pub initial_after_tax_guaranteed_income: i64,
    pub aew_optimal: f64,
    pub aew_full_spia: f64,
    pub welfare_gain_dollars: i64,
    pub guaranteed_floor_share_at_85: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct StrategyComparisonRowBundle {
    pub strategy_id: StrategyId,
    pub label: String,
    pub annuity_share: f64,
    pub initial_annual_real_income: i64,
    pub income_at_85_real: i64,
    pub income_at_95_real: i64,
    pub expected_real_bequest: i64,
    pub liquidity_at_age_80: i64,
    pub aew: f64,
    pub shortfall_age: Option<u16>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AgeTrajectoryColumnsBundle {
    pub ages: Vec<u16>,
    pub survival_buyer: Vec<f64>,
    pub survival_general_pop: Vec<f64>,
    pub income_tips_ladder: Vec<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub income_pre_ss_bridge: Option<Vec<i64>>,
    pub income_optimal_spia: Vec<i64>,
    pub income_full_spia: Vec<i64>,
    pub income_ss_floor: Vec<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SpiaPresetEntryBundle {
    pub id: String,
    pub name: String,
    pub short_name: String,
    pub tagline: String,
    pub summary: String,
    pub parameters: SpiaPresetParametersBundle,
    pub citation_ids: Vec<String>,
    pub pricing: SpiaPricingSummaryBundle,
    pub optimal: OptimalAnnuitizationSummaryBundle,
    pub strategies: Vec<StrategyComparisonRowBundle>,
    pub trajectory: AgeTrajectoryColumnsBundle,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PuzzleWaterfallStepBundle {
    pub step_id: String,
    pub label: String,
    pub friction_added: String,
    pub optimal_annuity_share: f64,
    pub delta_share: f64,
    pub aew: f64,
    pub mwr_buyer: f64,
    pub is_empirical_benchmark: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SocialSecurityClaimOptionBundle {
    pub claim_age: u16,
    pub benefit_factor: f64,
    pub annual_real_benefit: i64,
    pub pv_at_62_general_pop: i64,
    pub pv_at_62_healthy: i64,
    pub pv_at_62_female: i64,
    pub cumulative_real_at_85: i64,
    pub cumulative_real_at_90: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SocialSecurityBridgeComparisonBundle {
    pub bridge_tips_cost_at_67: i64,
    pub extra_annual_real_benefit: i64,
    pub implied_real_payout_rate_on_bridge_67: f64,
    pub implied_immediate_real_payout_rate_at_70: f64,
    pub private_real_spia_payout_rate_at_70: f64,
    pub private_nominal_spia_payout_rate_at_70: f64,
    pub mwr_delay_general_pop: f64,
    pub mwr_delay_healthy: f64,
    pub mwr_delay_female: f64,
    pub mwr_private_real_spia_general_pop: f64,
    pub mwr_private_real_spia_healthy: f64,
    pub breakeven_age_real: f64,
    pub breakeven_age_pv: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SocialSecurityBridgeSectionBundle {
    pub pia_annual_real: i64,
    pub real_rate: f64,
    pub insurer_load: f64,
    pub claiming_options: Vec<SocialSecurityClaimOptionBundle>,
    pub bridge_67_to_70: SocialSecurityBridgeComparisonBundle,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EarlyRetirementBridgeSummaryBundle {
    pub preset_id: String,
    pub purchase_age: u16,
    pub ss_start_age: u16,
    pub bridge_years: u16,
    pub bridge_annual_real: i64,
    pub tips_bridge_cost: i64,
    pub tips_bridge_payout_rate: f64,
    pub period_certain_spia_cost: i64,
    pub period_certain_payout_rate: f64,
    pub period_certain_cost_diff: i64,
    pub period_certain_mortality_credit_bps: f64,
    pub temp_life_gross_payout_rate: f64,
    pub temp_life_net_payout_rate: f64,
    pub temp_life_mortality_credit_bps: f64,
    pub temp_life_cum_mortality_prob: f64,
    pub remaining_investable_wealth: i64,
    pub bridge_share_of_wealth: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AssetLocationAccountRowBundle {
    pub account_type: AccountType,
    pub label: String,
    pub priority_rank: u8,
    pub priority_verdict: String,
    pub upfront_tax_rate: f64,
    pub upfront_tax_per_100k: i64,
    pub upfront_tax_cost_dollars: i64,
    pub exclusion_ratio: f64,
    pub basis_recovery_years: u16,
    pub after_tax_mwr_buyer: f64,
    pub optimal_annuity_share: f64,
    pub optimal_reserve_share: f64,
    pub optimal_drawdown_share: f64,
    pub aew_optimal: f64,
    pub aew_full_spia: f64,
    pub initial_after_tax_guaranteed_income: i64,
    pub expected_after_tax_bequest: i64,
    pub tax_treatment_summary: String,
    pub asset_location_note: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AssetLocationComparisonSectionBundle {
    pub preset_id: String,
    pub marginal_tax_rate: f64,
    pub ltcg_rate: f64,
    pub embedded_gain_share: f64,
    pub qlac_limit_2026: i64,
    pub qlac_limit_2027: i64,
    pub rmd_start_age: u16,
    pub accounts: Vec<AssetLocationAccountRowBundle>,
    pub citation_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HealthSweepSeriesBundle {
    pub mwr_buyer: Vec<f64>,
    pub optimal_annuity_share: Vec<f64>,
    pub aew_optimal: Vec<f64>,
    pub life_expectancy: Vec<f64>,
    pub breakeven_pv_age: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HealthSweepSectionBundle {
    pub health_multiplier_grid: Vec<f64>,
    pub by_preset: BTreeMap<String, HealthSweepSeriesBundle>,
}

/// Versioned contract for `apadgett-com/src/data/decision-lab-spia.json` (9 required sections).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SpiaWebBundle {
    pub meta: SpiaBundleMeta,
    pub presets: Vec<SpiaPresetEntryBundle>,
    pub puzzle_waterfall: Vec<PuzzleWaterfallStepBundle>,
    pub social_security_bridge: SocialSecurityBridgeSectionBundle,
    pub early_retirement_bridge: EarlyRetirementBridgeSummaryBundle,
    pub asset_location_comparison: AssetLocationComparisonSectionBundle,
    pub health_sweep: HealthSweepSectionBundle,
    pub validation: SpiaValidationSection,
    pub product_landscape: ProductLandscapeSection,
}
