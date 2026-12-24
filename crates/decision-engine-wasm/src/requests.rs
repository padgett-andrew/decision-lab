//! Clean v2.0 `camelCase` serde request wrappers bridging `@apadgett/decision-engine`
//! TypeScript payloads to `decision-engine` core functions with zero legacy aliases.

#[cfg(feature = "planning")]
use decision_engine::social_security::SocialSecurityLabInput;
#[cfg(feature = "studies")]
use decision_engine::spia::SpiaParams;
#[cfg(feature = "planning")]
use decision_engine::spia::{CouplesSpiaInput, PartnerSpiaInput};
#[cfg(feature = "planning")]
use decision_engine::types::FundingOrder;
#[cfg(feature = "studies")]
use decision_engine::types::{MortalityAnchors, MortalityBasis, Sex};
use serde::Deserialize;

#[cfg(feature = "studies")]
const fn default_one() -> f64 {
    1.0
}

#[cfg(feature = "studies")]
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

#[cfg(feature = "studies")]
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct EvaluateSpiaRequest {
    pub params: SpiaParams,
    #[serde(default)]
    pub anchors: Option<MortalityAnchors>,
    #[serde(default)]
    pub include_strategies: bool,
}

#[cfg(feature = "studies")]
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct SpiaParamsWithAnchors {
    pub params: SpiaParams,
    #[serde(default)]
    pub anchors: Option<MortalityAnchors>,
}

#[cfg(feature = "studies")]
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct SpiaBatchRequest {
    pub params_list: Vec<SpiaParams>,
    #[serde(default)]
    pub anchors: Option<MortalityAnchors>,
}

/// Canonical v2.0 nested request for `evaluateSpiaCouples` (zero flat/nested duality).
#[cfg(feature = "planning")]
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct EvaluateSpiaCouplesRequest {
    pub primary: SpiaParams,
    #[serde(default)]
    pub partner: Option<PartnerSpiaInput>,
    #[serde(default)]
    pub funding_order: FundingOrder,
    #[serde(default)]
    pub override_annuity_share: Option<f64>,
    #[serde(default)]
    pub anchors: Option<MortalityAnchors>,
}

#[cfg(feature = "planning")]
impl EvaluateSpiaCouplesRequest {
    pub(crate) fn into_core(self) -> (CouplesSpiaInput, Option<MortalityAnchors>) {
        (
            CouplesSpiaInput {
                primary: self.primary,
                partner: self.partner,
                funding_order: self.funding_order,
                override_annuity_share: self.override_annuity_share,
            },
            self.anchors,
        )
    }
}

#[cfg(feature = "planning")]
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct EvaluateSsLabRequest {
    #[serde(flatten)]
    pub input: SocialSecurityLabInput,
    #[serde(default)]
    pub anchors: Option<MortalityAnchors>,
}

#[cfg(all(test, feature = "planning"))]
mod tests {
    use super::*;

    #[test]
    fn couples_spia_v2_nested_request_deserializes_cleanly() {
        let nested_json = r#"{
            "primary": {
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
                "taxConfig": {
                    "filingStatus": "mfj",
                    "regimeMode": "progressive",
                    "stateCode": "MN"
                }
            },
            "partner": {
                "age": 63,
                "sex": "female",
                "healthMultiplier": 0.9,
                "ssAnnualReal": 24000,
                "ssStartAge": 67,
                "survivorPct": 0.75
            },
            "fundingOrder": "trad_first"
        }"#;
        let parsed: EvaluateSpiaCouplesRequest =
            serde_json::from_str(nested_json).expect("nested CouplesSpiaInput must deserialize");
        let (core, anc) = parsed.into_core();
        assert!(anc.is_none());
        assert_eq!(core.primary.purchase_age, 65);
        assert_eq!(core.funding_order, FundingOrder::TradFirst);
        assert_eq!(
            core.primary.tax_config.as_ref().and_then(|c| c.state_code),
            Some(decision_engine::tax::StateCode::MN)
        );
        let partner = core.partner.expect("partner must be present");
        assert!((partner.survivor_pct - 0.75).abs() < 1e-12);
        assert_eq!(partner.age, 63);
    }

    #[test]
    fn bucket_projection_v2_wire_contract_deserializes_cleanly() {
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
        let req: decision_engine::monte_carlo::BucketProjectionInput =
            serde_json::from_str(json).expect("BucketProjectionInput must deserialize");
        let (mc, target_age) = req.into_monte_carlo_input();
        assert_eq!(target_age, 65);
        assert!((mc.current_invested_assets - 500_000.0).abs() < 1e-6);
        assert_eq!(mc.annual_pre_tax_contribution, Some(24_000.0));
        assert_eq!(mc.annual_roth_contribution, Some(8_000.0));
        assert_eq!(mc.annual_taxable_contribution, Some(12_000.0));
    }

    #[test]
    fn v2_canonical_camel_case_wire_contracts_reject_legacy_aliases() {
        // Canonical decimal benefitCutRate succeeds.
        let ss_ok = r#"{
            "currentAge": 60,
            "primarySex": "male",
            "primaryHealthMultiplier": 1.0,
            "primaryPiaMonthly": 3000,
            "primaryClaimAge": 70,
            "targetRetirementAge": 62,
            "benefitCutRate": 0.23
        }"#;
        let ss_req: EvaluateSsLabRequest =
            serde_json::from_str(ss_ok).expect("canonical SS lab request must deserialize");
        assert!((ss_req.input.benefit_cut_rate - 0.23).abs() < 1e-12);

        // Legacy uppercase FilingStatus & mode alias are rejected in v2.0.
        assert!(serde_json::from_str::<decision_engine::types::FilingStatus>("\"MFJ\"").is_err());
        assert!(
            serde_json::from_str::<decision_engine::types::TaxRegimeMode>("\"PROGRESSIVE\"")
                .is_err()
        );
        // Legacy `baseline` alias on JointOptimizerInput / RetirementAgeSolverInput is rejected.
        assert!(
            serde_json::from_str::<decision_engine::optimizer::JointOptimizerInput>(
                r#"{ "baseline": { "currentInvestedAssets": 100000 } }"#
            )
            .is_err()
        );
        assert!(
            serde_json::from_str::<decision_engine::RetirementAgeSolverInput>(
                r#"{ "baseline": { "currentInvestedAssets": 100000 } }"#
            )
            .is_err()
        );

        // Canonical camelCase MortalityAnchors round-trips cleanly.
        let anc = decision_engine::mortality::default_mortality_anchors();
        let val = serde_json::to_value(&anc).expect("serialize MortalityAnchors");
        assert!(val["sourceLabel"].is_string());
        assert!(val["terminalAge"].is_number());
        assert!(val["anchorAges"].is_array());
        assert!(val.get("source_label").is_none());
    }
}
