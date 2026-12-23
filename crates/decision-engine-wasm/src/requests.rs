//! Serde request/response adapters bridging `@apadgett/decision-engine` TypeScript payloads
//! to `decision-engine` core functions with zero remapping overhead.

use decision_engine::monte_carlo::{HistoricalPortfolioWeights, MonteCarloInput};
use decision_engine::social_security::SocialSecurityLabInput;
use decision_engine::spia::{CouplesSpiaInput, PartnerSpiaInput, SpiaParams};
use decision_engine::tax::AnnualTaxInput;
use decision_engine::types::{
    AccountBalances, ColaMode, FundingOrder, MortalityAnchors, MortalityBasis, ReturnModelMode,
    Sex, SurvivorReductionRule, TaxConfig,
};
use serde::{Deserialize, Serialize};

const fn default_one() -> f64 {
    1.0
}
const fn default_ss_pia_annual() -> f64 {
    30_000.0
}
const fn default_real_rate() -> f64 {
    0.02
}
const fn default_inflation_rate() -> f64 {
    0.0225
}
const fn default_insurer_load() -> f64 {
    0.05
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct AnnualQxRequest {
    pub age: u16,
    #[serde(default)]
    pub sex: Sex,
    #[serde(default)]
    pub basis: MortalityBasis,
    #[serde(default = "default_one")]
    pub health_multiplier: f64,
    #[serde(default)]
    pub anchors: Option<MortalityAnchors>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct SurvivalCurveRequest {
    pub purchase_age: u16,
    #[serde(default)]
    pub sex: Sex,
    #[serde(default)]
    pub basis: MortalityBasis,
    #[serde(default = "default_one")]
    pub health_multiplier: f64,
    #[serde(default)]
    pub anchors: Option<MortalityAnchors>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct JointSurvivalRequest {
    pub primary_age: u16,
    #[serde(default)]
    pub primary_sex: Sex,
    #[serde(default = "default_one")]
    pub primary_health_multiplier: f64,
    pub partner_age: u16,
    #[serde(default)]
    pub partner_sex: Sex,
    #[serde(default = "default_one")]
    pub partner_health_multiplier: f64,
    #[serde(default)]
    pub basis: MortalityBasis,
    #[serde(default)]
    pub anchors: Option<MortalityAnchors>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct JointAnnuityPvRequest {
    pub primary_age: u16,
    #[serde(default)]
    pub primary_sex: Sex,
    #[serde(default = "default_one")]
    pub primary_health_multiplier: f64,
    pub partner_age: u16,
    #[serde(default)]
    pub partner_sex: Sex,
    #[serde(default = "default_one")]
    pub partner_health_multiplier: f64,
    #[serde(default)]
    pub basis: MortalityBasis,
    pub survivor_pct: f64,
    #[serde(default)]
    pub reduction_rule: SurvivorReductionRule,
    pub real_rate: f64,
    pub inflation_rate: f64,
    #[serde(default)]
    pub cola_mode: ColaMode,
    #[serde(default)]
    pub period_certain_years: u16,
    #[serde(default)]
    pub anchors: Option<MortalityAnchors>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct EvaluateSpiaRequest {
    pub params: SpiaParams,
    #[serde(default)]
    pub anchors: Option<MortalityAnchors>,
    #[serde(default)]
    pub include_strategies: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct SpiaParamsWithAnchors {
    pub params: SpiaParams,
    #[serde(default)]
    pub anchors: Option<MortalityAnchors>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct SpiaBatchRequest {
    pub params_list: Vec<SpiaParams>,
    #[serde(default)]
    pub anchors: Option<MortalityAnchors>,
}

/// Accepts BOTH nested `{ primary, partner, fundingOrder, overrideAnnuityShare, anchors }`
/// and flat `{ ...SpiaParams, partner, survivorPct, reductionRule, fundingOrder, anchors }`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct CouplesSpiaWasmRequest {
    #[serde(default)]
    pub primary: Option<SpiaParams>,
    #[serde(flatten)]
    pub flat_primary: SpiaParams,
    #[serde(default)]
    pub partner: Option<PartnerSpiaInput>,
    #[serde(default)]
    pub survivor_pct: Option<f64>,
    #[serde(default)]
    pub reduction_rule: Option<SurvivorReductionRule>,
    #[serde(default)]
    pub funding_order: FundingOrder,
    #[serde(default)]
    pub override_annuity_share: Option<f64>,
    #[serde(default)]
    pub anchors: Option<MortalityAnchors>,
}

impl CouplesSpiaWasmRequest {
    pub(crate) fn into_core(self) -> (CouplesSpiaInput, Option<MortalityAnchors>) {
        let primary = match self.primary {
            Some(mut p) => {
                if p.tax_config.is_none() {
                    p.tax_config = self.flat_primary.tax_config;
                }
                p
            }
            None => self.flat_primary,
        };
        let partner = self.partner.map(|mut p| {
            if let Some(sp) = self.survivor_pct {
                p.survivor_pct = sp;
            }
            if let Some(rr) = self.reduction_rule {
                p.reduction_rule = rr;
            }
            p
        });
        (
            CouplesSpiaInput {
                primary,
                partner,
                funding_order: self.funding_order,
                override_annuity_share: self.override_annuity_share,
            },
            self.anchors,
        )
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct EvaluateSsLabRequest {
    #[serde(flatten)]
    pub input: SocialSecurityLabInput,
    #[serde(default)]
    pub anchors: Option<MortalityAnchors>,
}

impl EvaluateSsLabRequest {
    pub(crate) fn normalized(mut self) -> Self {
        // Accept both decimal (0.15 / 0.23) and percentage points (15 / 23) for `benefitCutPct`.
        if self.input.benefit_cut_rate > 1.0 && self.input.benefit_cut_rate <= 50.0 {
            self.input.benefit_cut_rate /= 100.0;
        }
        self
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct EvaluateSsBridgeRequest {
    #[serde(default = "default_ss_pia_annual")]
    pub pia_annual_real: f64,
    #[serde(default = "default_real_rate")]
    pub real_rate: f64,
    #[serde(default = "default_inflation_rate")]
    pub inflation_rate: f64,
    #[serde(default = "default_insurer_load")]
    pub insurer_load: f64,
    #[serde(default)]
    pub anchors: Option<MortalityAnchors>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ComputeAnnualTaxRequest {
    pub input: AnnualTaxInput,
    #[serde(default)]
    pub config: TaxConfig,
}

/// Dedicated compact input matching `packages/decision-engine/src/types-planning.ts:BucketProjectionInput`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct CompactBucketProjectionInput {
    pub current_age: f64,
    pub target_age: u16,
    pub balances: AccountBalances,
    #[serde(default)]
    pub annual_pre_tax_contribution: f64,
    #[serde(default)]
    pub annual_roth_contribution: f64,
    #[serde(default)]
    pub annual_taxable_contribution: f64,
    pub expected_real_return_pct: f64,
    pub return_volatility_pct: f64,
    #[serde(default)]
    pub return_model: Option<ReturnModelMode>,
    #[serde(default)]
    pub portfolio_weights: Option<HistoricalPortfolioWeights>,
    #[serde(default)]
    pub block_size_years: Option<u16>,
    #[serde(default)]
    pub simulations: Option<usize>,
    #[serde(default)]
    pub seed: Option<u32>,
}

/// Accepts either compact `BucketProjectionInput` or a full `MonteCarloInput` with optional `targetAge`.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum ProjectBucketsWasmRequest {
    Compact(CompactBucketProjectionInput),
    Full {
        #[serde(flatten)]
        input: Box<MonteCarloInput>,
        #[serde(default, rename = "targetAge")]
        target_age: Option<u16>,
    },
}

impl ProjectBucketsWasmRequest {
    pub(crate) fn into_mc_and_target(self) -> (MonteCarloInput, u16) {
        match self {
            Self::Compact(c) => {
                let target_age = c.target_age;
                let total_annual_contrib = c.annual_pre_tax_contribution.max(0.0)
                    + c.annual_roth_contribution.max(0.0)
                    + c.annual_taxable_contribution.max(0.0);
                let mc = MonteCarloInput {
                    current_invested_assets: c.balances.total().max(0.0),
                    current_age: c.current_age,
                    target_retirement_age: f64::from(target_age).max(c.current_age),
                    life_expectancy_age: (f64::from(target_age) + 20.0).clamp(90.0, 105.0),
                    monthly_savings_contribution: total_annual_contrib / 12.0,
                    annual_retirement_spend: 0.0,
                    social_security_monthly_est: 0.0,
                    social_security_start_age: 67.0,
                    expected_real_return_pct: c.expected_real_return_pct,
                    return_volatility_pct: c.return_volatility_pct,
                    safe_withdrawal_rate_pct: 4.0,
                    taxable_invested_assets: Some(c.balances.taxable.max(0.0)),
                    retirement_pre_tax_assets: Some(c.balances.traditional.max(0.0)),
                    retirement_roth_assets: Some(c.balances.roth.max(0.0)),
                    return_model: c.return_model,
                    portfolio_weights: c.portfolio_weights,
                    block_size_years: c.block_size_years,
                    simulations: c.simulations,
                    seed: c.seed,
                    annual_pre_tax_contribution: Some(c.annual_pre_tax_contribution.max(0.0)),
                    annual_roth_contribution: Some(c.annual_roth_contribution.max(0.0)),
                    annual_taxable_contribution: Some(c.annual_taxable_contribution.max(0.0)),
                    ..MonteCarloInput::default()
                };
                (mc, target_age)
            }
            Self::Full { input, target_age } => {
                let resolved = target_age.unwrap_or_else(|| {
                    input.target_retirement_age.round().clamp(18.0, 105.0) as u16
                });
                (*input, resolved)
            }
        }
    }
}

/// Output shape matching `packages/decision-engine/src/types-planning.ts:BucketProjectionResult`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct BucketProjectionWasmResult {
    pub target_age: u16,
    pub p25: AccountBalances,
    pub p50: AccountBalances,
    pub p75: AccountBalances,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn couples_spia_request_accepts_flat_and_nested_shapes() {
        let flat_json = r#"{
            "purchaseAge": 65,
            "sex": "male",
            "traditionalBalance": 600000,
            "taxableBalance": 200000,
            "rothBalance": 100000,
            "targetAnnualSpending": 80000,
            "ssAnnualReal": 32000,
            "ssStartAge": 67,
            "realRate": 0.02,
            "inflationRate": 0.0225,
            "insurerLoad": 0.05,
            "colaMode": "real_cpi",
            "periodCertainYears": 0,
            "healthMultiplier": 1.0,
            "riskAversion": 3.0,
            "bequestStrength": 0.5,
            "ltcShockProb": 0.4,
            "ltcShockCost": 100000,
            "planningAge": 95,
            "marginalTaxRate": 0.22,
            "embeddedGainShare": 0.4,
            "survivorPct": 0.75,
            "fundingOrder": "trad_first",
            "partner": {
                "age": 63,
                "sex": "female",
                "healthMultiplier": 0.9,
                "ssAnnualReal": 24000,
                "ssStartAge": 67
            }
        }"#;
        let parsed: CouplesSpiaWasmRequest =
            serde_json::from_str(flat_json).expect("flat CouplesSpiaInput must deserialize");
        let (core, anc) = parsed.into_core();
        assert!(anc.is_none());
        assert_eq!(core.primary.purchase_age, 65);
        assert_eq!(core.funding_order, FundingOrder::TradFirst);
        let partner = core.partner.expect("partner must be present");
        assert!((partner.survivor_pct - 0.75).abs() < 1e-12);
        assert_eq!(partner.age, 63);
    }

    #[test]
    fn bucket_projection_request_accepts_compact_ts_shape() {
        let json = r#"{
            "currentAge": 45,
            "targetAge": 65,
            "balances": { "traditional": 300000, "taxable": 150000, "roth": 50000 },
            "annualPreTaxContribution": 24000,
            "annualRothContribution": 8000,
            "annualTaxableContribution": 12000,
            "expectedRealReturnPct": 5.5,
            "returnVolatilityPct": 12.0,
            "simulations": 100,
            "seed": 42
        }"#;
        let req: ProjectBucketsWasmRequest =
            serde_json::from_str(json).expect("compact BucketProjectionInput must deserialize");
        let (mc, target_age) = req.into_mc_and_target();
        assert_eq!(target_age, 65);
        assert!((mc.current_invested_assets - 500_000.0).abs() < 1e-6);
        assert_eq!(mc.annual_pre_tax_contribution, Some(24_000.0));
        assert_eq!(mc.annual_roth_contribution, Some(8_000.0));
        assert_eq!(mc.annual_taxable_contribution, Some(12_000.0));
    }

    #[test]
    fn ss_lab_request_normalizes_percentage_benefit_cut() {
        let json = r#"{
            "primaryAge": 60,
            "primarySex": "male",
            "primaryHealthMultiplier": 1.0,
            "primaryPiaMonthly": 3000,
            "primaryClaimAge": 70,
            "targetRetirementAge": 62,
            "benefitCutPct": 23
        }"#;
        let req: EvaluateSsLabRequest = serde_json::from_str::<EvaluateSsLabRequest>(json)
            .expect("SS lab request must deserialize")
            .normalized();
        assert!((req.input.benefit_cut_rate - 0.23).abs() < 1e-12);
    }

    #[test]
    fn joint_optimizer_request_accepts_ts_aliases() {
        let json = r#"{
            "baseline": {
                "currentInvestedAssets": 1200000,
                "currentAge": 62,
                "targetRetirementAge": 62,
                "lifeExpectancyAge": 92,
                "monthlySavingsContribution": 0,
                "annualRetirementSpend": 72000,
                "socialSecurityMonthlyEst": 2500,
                "socialSecurityStartAge": 67,
                "expectedRealReturnPct": 5.0,
                "returnVolatilityPct": 12.0,
                "safeWithdrawalRatePct": 4.0
            },
            "goal": "balanced",
            "maxSpiaShare": 0.35,
            "primaryPiaMonthly": 2500,
            "simulations": 100
        }"#;
        let req: decision_engine::optimizer::JointOptimizerInput =
            serde_json::from_str(json).expect("JointOptimizerInput TS aliases must deserialize");
        assert!((req.max_annuity_share - 0.35).abs() < 1e-12);
        assert_eq!(req.simulations, Some(100));
    }

    #[test]
    fn v1_1_camel_case_wire_contracts_round_trip_cleanly() {
        // 1. list_state_tax_summaries camelCase fields
        let states = decision_engine::tax::list_state_tax_summaries();
        assert_eq!(states.len(), 51);
        let states_json = serde_json::to_value(&states).expect("serialize states");
        let mn = states_json
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["code"] == "MN")
            .expect("MN present");
        assert_eq!(mn["regime"], "progressive");
        assert!(mn["topMarginalRate"].as_f64().unwrap() > 0.09);
        assert!(mn["taxesSocialSecurityNote"].is_string());
        assert!(mn["retirementIncomeNote"].is_string());

        // 2. RetirementAgeSolverInput + Result exact camelCase fields
        let retire_json = r#"{
            "baseline": {
                "currentInvestedAssets": 450000,
                "currentAge": 34,
                "targetRetirementAge": 56,
                "lifeExpectancyAge": 92,
                "monthlySavingsContribution": 4500,
                "annualRetirementSpend": 90000,
                "socialSecurityMonthlyEst": 2500,
                "socialSecurityStartAge": 67,
                "expectedRealReturnPct": 5.5,
                "returnVolatilityPct": 12.0,
                "safeWithdrawalRatePct": 4.0,
                "annualIncomeGross": 240000,
                "taxConfig": {
                    "filingStatus": "mfj",
                    "regimeMode": "progressive",
                    "stateCode": "MN",
                    "localTaxRate": 0.0
                },
                "adoptedStrategies": {
                    "contributionMix": {
                        "enabled": true,
                        "roth401kSharePct": 50,
                        "partnerRoth401kSharePct": 50
                    }
                }
            },
            "minAge": 52,
            "maxAge": 58,
            "simulations": 60,
            "computeLevers": true
        }"#;
        let retire_req: decision_engine::RetirementAgeSolverInput =
            serde_json::from_str(retire_json).expect("RetirementAgeSolverInput must deserialize");
        assert_eq!(
            retire_req.monte_carlo_base.annual_income_gross,
            Some(240_000.0)
        );
        assert_eq!(
            retire_req
                .monte_carlo_base
                .tax_config
                .as_ref()
                .unwrap()
                .state_code,
            Some(decision_engine::tax::StateCode::MN)
        );
        let retire_out =
            decision_engine::solve_retirement_age(&retire_req).expect("solve_retirement_age");
        let retire_val = serde_json::to_value(&retire_out).expect("serialize result");
        assert!(retire_val["curve"][0]["retirementAge"].is_number());
        assert!(retire_val["curve"][0]["calendarYear"].is_number());
        assert!(retire_val["curve"][0]["pre59BridgeYearsRequired"].is_number());
        assert!(retire_val["curve"][0]["pre59BridgeYearsFunded"].is_number());
        assert!(retire_val["curve"][0]["medianLifetimeTax"].is_number());
        assert!(retire_val["levers"]["extraSavings500MoYearsEarlier"].is_number());
        assert!(retire_val["levers"]["lowerSpend10kYrYearsEarlier"].is_number());
        assert!(retire_val["levers"]["guardrailsYearsEarlier"].is_number());

        // 3. 5-goal JointOptimizerInput + ContributionMix + CouplesSpia + SS Lab taxConfig
        let opt_json = r#"{
            "monteCarloBase": {
                "currentInvestedAssets": 450000,
                "currentAge": 34,
                "targetRetirementAge": 58,
                "lifeExpectancyAge": 92,
                "monthlySavingsContribution": 4500,
                "annualRetirementSpend": 90000,
                "socialSecurityMonthlyEst": 2500,
                "socialSecurityStartAge": 67,
                "expectedRealReturnPct": 5.5,
                "returnVolatilityPct": 12.0,
                "safeWithdrawalRatePct": 4.0
            },
            "goal": "early_retirement",
            "includeContributionMix": true,
            "annualWorkplace401kTotal": 46000,
            "annualIncomeGross": 240000,
            "current401kRothSharePct": 0,
            "simulations": 60
        }"#;
        let opt_req: decision_engine::optimizer::JointOptimizerInput =
            serde_json::from_str(opt_json).expect("v1.1 JointOptimizerInput must deserialize");
        assert!(opt_req.include_contribution_mix);
        assert_eq!(
            opt_req.goal,
            decision_engine::optimizer::JointOptimizationGoal::EarlyRetirement
        );

        let spia_nested_top_tax = r#"{
            "primary": { "purchaseAge": 65, "traditionalBalance": 500000 },
            "taxConfig": { "filingStatus": "single", "regimeMode": "progressive", "stateCode": "MN" }
        }"#;
        let spia_req: CouplesSpiaWasmRequest =
            serde_json::from_str(spia_nested_top_tax).expect("nested SPIA + top taxConfig");
        let (core_spia, _) = spia_req.into_core();
        assert_eq!(
            core_spia
                .primary
                .tax_config
                .as_ref()
                .and_then(|c| c.state_code),
            Some(decision_engine::tax::StateCode::MN)
        );

        let ss_with_tax = r#"{
            "primaryAge": 62,
            "primaryPiaMonthly": 3000,
            "primaryClaimAge": 67,
            "taxConfig": { "filingStatus": "mfj", "regimeMode": "progressive", "stateCode": "MN" }
        }"#;
        let ss_req: EvaluateSsLabRequest =
            serde_json::from_str(ss_with_tax).expect("SS lab with taxConfig");
        assert_eq!(
            ss_req.input.tax_config.as_ref().and_then(|c| c.state_code),
            Some(decision_engine::tax::StateCode::MN)
        );
    }
}
