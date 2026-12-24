//! Complete Draft 2020-12 JSON Schema catalogs for auto-generating TypeScript wire
//! contracts in `packages/decision-engine/src/generated/` (`scripts/generate-ts-types.mjs`).
//!
//! Uses `schemars::generate::Contract::Deserialize` for input structs and
//! `schemars::generate::Contract::Serialize` for output structs so TypeScript `?` optionality
//! matches Rust `serde` wire behavior with zero heuristics.

use decision_engine::monte_carlo::{
    BucketProjectionInput, BucketProjectionResult, FiWaterfall, GuardrailAction,
    GuardrailYearInput, GuardrailYearResult, GuardrailsSummary, GuytonKlingerConfig,
    HistoricalAnnualReturn, HistoricalBlendRequest, HistoricalDataSpan, HistoricalPortfolioWeights,
    HistoricalStatsSummary, MonteCarloInput, MonteCarloResult, MonteCarloScenarioSnapshot,
    MonteCarloSensitivity, MonteCarloSpiaSummary, MonteCarloTaxSummary, MonteCarloYearPoint,
    PlanningLifeEvent, ProjectedBucketsSummary, RetirementAgeLevers, RetirementAgePoint,
    RetirementAgeSolverInput, RetirementAgeSolverResult,
};
use decision_engine::nfl::{
    NflAirDensityRequest, NflClockState, NflDomeEquivRequest, NflEvalRequest, NflEwpaCurvePoint,
    NflEwpaCurveRequest, NflFourthDownEval, NflKickPosterior, NflKickPosteriorRequest,
    NflKickerProfile, NflLabState, NflModelParams, NflPuntLookupEntry, NflPuntSummary,
    NflRecommendedAction, NflTimeoutValueRequest, NflWinProbRequest,
};
use decision_engine::optimizer::{
    JointComparisonPoint, JointLeverAttribution, JointLeverId, JointOptimizationGoal,
    JointOptimizerCandidate, JointOptimizerDeltas, JointOptimizerInput, JointOptimizerResult,
};
use decision_engine::screening::{
    ConfusionMetrics, PrevalenceCurvePoint, PrevalenceCurveRequest, RegimeInterval, RegimeLosses,
    ScreeningEvaluation, ScreeningParams, ScreeningRegime, SingleTestThresholds, TwoStageMetrics,
    TwoStageOperatingChars,
};
use decision_engine::social_security::{
    BridgeFundingMode, CumulativeSsPoint, PartnerSsInput, SocialSecurityLabInput,
    SocialSecurityLabResult, SsAgeGridEntry,
};
use decision_engine::spia::{
    CouplesSpiaInput, CouplesSpiaResult, EarlyRetirementBridge, OptimalResult, PartnerSpiaInput,
    SelectedAllocationSummary, SpiaEvaluation, SpiaIncomeFloorPoint, SpiaParams, SpiaPricing,
    StrategySummary,
};
use decision_engine::tax::{
    RothBracketSweepEntry, RothConversionLabInput, RothConversionLabResult, RothConversionYearRow,
    StateCode, StateTaxRegime, StateTaxSummary,
};
use decision_engine::types::{
    AccountBalances, AccountType, AdoptedContributionMixStrategy, AdoptedRothConversionStrategy,
    AdoptedSocialSecurityStrategy, AdoptedSpiaStrategy, AdoptedStrategies, ColaMode, FilingStatus,
    FundingOrder, MortalityAnchors, MortalityBasis, ReturnModelMode, Sex, StrategyId,
    SurvivorReductionRule, TaxConfig, TaxRegimeMode, WithdrawalStrategyMode,
};
use schemars::generate::{Contract, SchemaSettings};
use schemars::JsonSchema;
use serde_json::{Map, Value};

#[allow(dead_code)]
#[derive(JsonSchema)]
#[serde(rename_all = "camelCase")]
struct StudiesInputs {
    sex: Sex,
    mortality_basis: MortalityBasis,
    survivor_reduction_rule: SurvivorReductionRule,
    cola_mode: ColaMode,
    account_type: AccountType,
    strategy_id: StrategyId,
    funding_order: FundingOrder,
    account_balances: AccountBalances,
    mortality_anchors: MortalityAnchors,
    spia_params: SpiaParams,
    nfl_punt_lookup_entry: NflPuntLookupEntry,
    nfl_model_params: NflModelParams,
    nfl_kicker_profile: NflKickerProfile,
    nfl_lab_state: NflLabState,
    nfl_eval_request: NflEvalRequest,
    nfl_ewpa_curve_request: NflEwpaCurveRequest,
    nfl_kick_posterior_request: NflKickPosteriorRequest,
    nfl_air_density_request: NflAirDensityRequest,
    nfl_dome_equiv_request: NflDomeEquivRequest,
    nfl_win_prob_request: NflWinProbRequest,
    nfl_timeout_value_request: NflTimeoutValueRequest,
    screening_params: ScreeningParams,
    prevalence_curve_request: PrevalenceCurveRequest,
}

#[allow(dead_code)]
#[derive(JsonSchema)]
#[serde(rename_all = "camelCase")]
struct StudiesOutputs {
    survival_curve: decision_engine::types::SurvivalCurve,
    spia_pricing: SpiaPricing,
    early_retirement_bridge: EarlyRetirementBridge,
    optimal_result: OptimalResult,
    strategy_summary: StrategySummary,
    spia_evaluation: SpiaEvaluation,
    nfl_kick_posterior: NflKickPosterior,
    nfl_punt_summary: NflPuntSummary,
    nfl_clock_state: NflClockState,
    nfl_ewpa_curve_point: NflEwpaCurvePoint,
    nfl_recommended_action: NflRecommendedAction,
    nfl_fourth_down_eval: NflFourthDownEval,
    screening_regime: ScreeningRegime,
    confusion_metrics: ConfusionMetrics,
    two_stage_operating_chars: TwoStageOperatingChars,
    two_stage_metrics: TwoStageMetrics,
    regime_losses: RegimeLosses,
    single_test_thresholds: SingleTestThresholds,
    regime_interval: RegimeInterval,
    screening_evaluation: ScreeningEvaluation,
    prevalence_curve_point: PrevalenceCurvePoint,
}

#[allow(dead_code)]
#[derive(JsonSchema)]
#[serde(rename_all = "camelCase")]
struct PlanningInputs {
    filing_status: FilingStatus,
    tax_regime_mode: TaxRegimeMode,
    return_model_mode: ReturnModelMode,
    withdrawal_strategy_mode: WithdrawalStrategyMode,
    state_code: StateCode,
    tax_config: TaxConfig,
    adopted_spia_strategy: AdoptedSpiaStrategy,
    adopted_social_security_strategy: AdoptedSocialSecurityStrategy,
    adopted_roth_conversion_strategy: AdoptedRothConversionStrategy,
    adopted_contribution_mix_strategy: AdoptedContributionMixStrategy,
    adopted_strategies: AdoptedStrategies,
    partner_spia_input: PartnerSpiaInput,
    couples_spia_input: CouplesSpiaInput,
    bridge_funding_mode: BridgeFundingMode,
    partner_ss_input: PartnerSsInput,
    social_security_lab_input: SocialSecurityLabInput,
    roth_conversion_lab_input: RothConversionLabInput,
    planning_life_event: PlanningLifeEvent,
    historical_annual_return: HistoricalAnnualReturn,
    historical_portfolio_weights: HistoricalPortfolioWeights,
    historical_blend_request: HistoricalBlendRequest,
    guyton_klinger_config: GuytonKlingerConfig,
    guardrail_year_input: GuardrailYearInput,
    monte_carlo_input: MonteCarloInput,
    bucket_projection_input: BucketProjectionInput,
    retirement_age_solver_input: RetirementAgeSolverInput,
    joint_optimization_goal: JointOptimizationGoal,
    joint_optimizer_input: JointOptimizerInput,
}

#[allow(dead_code)]
#[derive(JsonSchema)]
#[serde(rename_all = "camelCase")]
struct PlanningOutputs {
    state_tax_regime: StateTaxRegime,
    state_tax_summary: StateTaxSummary,
    spia_income_floor_point: SpiaIncomeFloorPoint,
    selected_allocation_summary: SelectedAllocationSummary,
    couples_spia_result: CouplesSpiaResult,
    cumulative_ss_point: CumulativeSsPoint,
    ss_age_grid_entry: SsAgeGridEntry,
    social_security_lab_result: SocialSecurityLabResult,
    roth_conversion_year_row: RothConversionYearRow,
    roth_bracket_sweep_entry: RothBracketSweepEntry,
    roth_conversion_lab_result: RothConversionLabResult,
    historical_data_span: HistoricalDataSpan,
    historical_stats_summary: HistoricalStatsSummary,
    guardrail_action: GuardrailAction,
    guardrail_year_result: GuardrailYearResult,
    guardrails_summary: GuardrailsSummary,
    fi_waterfall: FiWaterfall,
    monte_carlo_scenario_snapshot: MonteCarloScenarioSnapshot,
    monte_carlo_sensitivity: MonteCarloSensitivity,
    monte_carlo_year_point: MonteCarloYearPoint,
    monte_carlo_tax_summary: MonteCarloTaxSummary,
    monte_carlo_spia_summary: MonteCarloSpiaSummary,
    projected_buckets_summary: ProjectedBucketsSummary,
    monte_carlo_result: MonteCarloResult,
    bucket_projection_result: BucketProjectionResult,
    retirement_age_point: RetirementAgePoint,
    retirement_age_levers: RetirementAgeLevers,
    retirement_age_solver_result: RetirementAgeSolverResult,
    joint_lever_id: JointLeverId,
    joint_optimizer_deltas: JointOptimizerDeltas,
    joint_optimizer_candidate: JointOptimizerCandidate,
    joint_lever_attribution: JointLeverAttribution,
    joint_comparison_point: JointComparisonPoint,
    joint_optimizer_result: JointOptimizerResult,
}

fn schema_defs_for<T: JsonSchema>(contract: Contract) -> Result<Map<String, Value>, String> {
    let settings = SchemaSettings::draft2020_12().with(|s| {
        s.contract = contract;
    });
    let gen = settings.into_generator();
    let root = serde_json::to_value(gen.into_root_schema_for::<T>())
        .map_err(|e| format!("failed to convert schema: {e}"))?;
    Ok(root
        .get("$defs")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default())
}

fn merge_input_output_catalog<I: JsonSchema, O: JsonSchema>(title: &str) -> Result<Value, String> {
    // Outputs use Contract::Serialize first, then inputs use Contract::Deserialize so any
    // shared input struct (e.g. AdoptedStrategies, SpiaParams) keeps its input optionality.
    let mut defs = schema_defs_for::<O>(Contract::Serialize)?;
    for (k, v) in schema_defs_for::<I>(Contract::Deserialize)? {
        defs.insert(k, v);
    }
    let mut root = Map::new();
    root.insert(
        "$schema".to_string(),
        Value::String("https://json-schema.org/draft/2020-12/schema".to_string()),
    );
    root.insert("title".to_string(), Value::String(title.to_string()));
    root.insert("$defs".to_string(), Value::Object(defs));
    Ok(Value::Object(root))
}

pub fn studies_api_schema_value() -> Result<Value, String> {
    merge_input_output_catalog::<StudiesInputs, StudiesOutputs>("StudiesApiCatalog")
}

pub fn planning_api_schema_value() -> Result<Value, String> {
    merge_input_output_catalog::<PlanningInputs, PlanningOutputs>("PlanningApiCatalog")
}
