//! Actuarial mortality regression, analytical identity, v2.0 camelCase serde contract,
//! and strict zero-I/O purity tests for `decision-engine`.

use std::fs;
use std::path::Path;

use decision_engine::mortality::{
    annual_qx_at_age, default_mortality_anchors, joint_annuity_pv_factor, joint_survival_curve,
    joint_survival_from_curves, single_annuity_pv_factor, survival_curve, survival_prob_at_age,
};
use decision_engine::types::{
    AccountBalances, AccountType, AdoptedRothConversionStrategy, AdoptedSocialSecurityStrategy,
    AdoptedSpiaStrategy, AdoptedStrategies, ColaMode, FilingStatus, FundingOrder, MortalityAnchors,
    MortalityBasis, Sex, StrategyId, SurvivorReductionRule, TaxConfig, TaxRegimeMode,
};
use serde::Deserialize;

const REGRESSION_JSON: &str = include_str!("fixtures/actuarial_regression.json");
const MORTALITY_TOL: f64 = 1e-9;

#[derive(Debug, Deserialize)]
struct RegressionFixture {
    qx_probes: Vec<QxProbe>,
}

#[derive(Debug, Deserialize)]
struct QxProbe {
    age: u16,
    sex: Sex,
    basis: MortalityBasis,
    health_multiplier: f64,
    qx: f64,
}

fn load_fixture() -> RegressionFixture {
    serde_json::from_str(REGRESSION_JSON).expect("actuarial_regression.json must deserialize")
}

#[test]
fn mortality_anchors_and_qx_probes_satisfy_gompertz_and_regression_checks() {
    let fixture = load_fixture();
    let anchors = default_mortality_anchors();
    anchors.validate().expect("default anchors must be valid");
    assert_eq!(anchors.anchor_ages.len(), 16);
    assert_eq!(anchors.anchor_ages[0], 40);
    assert_eq!(anchors.terminal_age, 115);

    // Annuitant mortality must be strictly lower than general population at ages 60..90.
    for idx in 4..10 {
        assert!(anchors.annuitant_male_qx[idx] < anchors.male_qx[idx]);
        assert!(anchors.annuitant_female_qx[idx] < anchors.female_qx[idx]);
        assert!(anchors.female_qx[idx] < anchors.male_qx[idx]);
    }

    for probe in &fixture.qx_probes {
        let actual = annual_qx_at_age(probe.age, probe.sex, probe.basis, probe.health_multiplier)
            .expect("qx probe should succeed");
        let diff = (actual - probe.qx).abs();
        assert!(
            diff < MORTALITY_TOL,
            "qx({:?}, {:?}, age={}, h={}): actual={actual:.12}, expected={:.12}",
            probe.sex,
            probe.basis,
            probe.age,
            probe.health_multiplier,
            probe.qx
        );
    }
}

#[test]
fn survival_curve_and_annuity_pv_analytical_identities_hold() {
    let male = survival_curve(65, Sex::Male, MortalityBasis::GeneralPop, 1.0).unwrap();
    let female = survival_curve(65, Sex::Female, MortalityBasis::GeneralPop, 1.0).unwrap();
    let healthy = survival_curve(65, Sex::Unisex, MortalityBasis::GeneralPop, 0.72).unwrap();
    let avg = survival_curve(65, Sex::Unisex, MortalityBasis::GeneralPop, 1.0).unwrap();

    for curve in [&male, &female, &healthy, &avg] {
        assert_eq!(curve.survival[0], 1.0);
        assert_eq!(*curve.survival.last().unwrap(), 0.0);
        assert!(curve.survival.windows(2).all(|w| w[1] <= w[0] + 1e-15));
        let death_sum: f64 = curve.death_probs.iter().sum();
        assert!((death_sum - 1.0).abs() < 1e-12);
        let le_from_mid: f64 = curve.mid_year_survival.iter().sum();
        assert!((le_from_mid - curve.life_expectancy).abs() < 1e-12);
    }

    assert!(female.life_expectancy > male.life_expectancy);
    assert!(healthy.life_expectancy > avg.life_expectancy);
    assert!(survival_prob_at_age(&healthy, 90) > survival_prob_at_age(&avg, 90));

    // Zero-discount, zero-inflation real annuity PV factor equals mid-year life expectancy!
    let pv_zero_rate = single_annuity_pv_factor(&avg, 0.0, 0.0, ColaMode::RealCpi, 0).unwrap();
    assert!((pv_zero_rate - avg.life_expectancy).abs() < 1e-12);

    // Period-certain strictly increases PV factor; higher real rate strictly decreases PV factor.
    let pv_0 = single_annuity_pv_factor(&avg, 0.02, 0.0225, ColaMode::RealCpi, 0).unwrap();
    let pv_10 = single_annuity_pv_factor(&avg, 0.02, 0.0225, ColaMode::RealCpi, 10).unwrap();
    let pv_hi_r = single_annuity_pv_factor(&avg, 0.04, 0.0225, ColaMode::RealCpi, 0).unwrap();
    assert!(pv_10 > pv_0);
    assert!(pv_0 > pv_hi_r);
}

#[test]
fn couples_joint_and_survivor_market_payouts_and_period_certain_behave_monotonically() {
    let joint = joint_survival_curve(
        65,
        Sex::Male,
        1.0,
        63,
        Sex::Female,
        1.0,
        MortalityBasis::Annuitant,
    )
    .unwrap();
    let pv_50 = joint_annuity_pv_factor(
        &joint,
        0.50,
        SurvivorReductionRule::EitherDeath,
        0.02,
        0.0225,
        ColaMode::RealCpi,
        0,
    )
    .unwrap();
    let pv_75 = joint_annuity_pv_factor(
        &joint,
        0.75,
        SurvivorReductionRule::EitherDeath,
        0.02,
        0.0225,
        ColaMode::RealCpi,
        0,
    )
    .unwrap();
    let pv_100 = joint_annuity_pv_factor(
        &joint,
        1.00,
        SurvivorReductionRule::EitherDeath,
        0.02,
        0.0225,
        ColaMode::RealCpi,
        0,
    )
    .unwrap();
    let pv_100_pc10 = joint_annuity_pv_factor(
        &joint,
        1.00,
        SurvivorReductionRule::EitherDeath,
        0.02,
        0.0225,
        ColaMode::RealCpi,
        10,
    )
    .unwrap();

    assert!(pv_50 < pv_75 && pv_75 < pv_100 && pv_100 < pv_100_pc10);
}

#[test]
fn serde_v2_wire_contracts_are_strict_camel_case_with_zero_legacy_aliases() {
    assert_eq!(serde_json::to_string(&Sex::Unisex).unwrap(), r#""unisex""#);
    assert_eq!(
        serde_json::to_string(&MortalityBasis::GeneralPop).unwrap(),
        r#""general_pop""#
    );
    assert_eq!(
        serde_json::to_string(&ColaMode::Fixed3Pct).unwrap(),
        r#""fixed_3pct""#
    );
    assert_eq!(
        serde_json::to_string(&AccountType::TraditionalIra).unwrap(),
        r#""traditional_ira""#
    );
    assert_eq!(
        serde_json::to_string(&StrategyId::SelfInsure6040).unwrap(),
        r#""self_insure_60_40""#
    );
    assert_eq!(
        serde_json::to_string(&FilingStatus::Mfj).unwrap(),
        r#""mfj""#
    );
    assert_eq!(
        serde_json::to_string(&TaxRegimeMode::Progressive).unwrap(),
        r#""progressive""#
    );

    // Legacy uppercase PostgreSQL aliases are rejected in v2.0.
    assert!(serde_json::from_str::<FilingStatus>(r#""MFJ""#).is_err());
    assert!(serde_json::from_str::<FilingStatus>(r#""SINGLE""#).is_err());
    assert!(serde_json::from_str::<TaxRegimeMode>(r#""PROGRESSIVE""#).is_err());
    assert!(serde_json::from_str::<TaxRegimeMode>(r#""FLAT""#).is_err());

    // MortalityAnchors uses unified camelCase for interactive WASM wire contracts.
    let anchors_val = serde_json::to_value(default_mortality_anchors()).unwrap();
    assert!(anchors_val.get("sourceLabel").is_some());
    assert!(anchors_val.get("anchorAges").is_some());
    assert!(anchors_val.get("annuitantFemaleQx").is_some());
    assert!(anchors_val.get("source_label").is_none());
    let _: MortalityAnchors = serde_json::from_value(anchors_val).unwrap();

    // SurvivalCurve & AdoptedStrategies use camelCase.
    let curve = survival_curve(65, Sex::Female, MortalityBasis::GeneralPop, 0.85).unwrap();
    let curve_val = serde_json::to_value(&curve).unwrap();
    assert!(curve_val.get("purchaseAge").is_some());
    assert!(curve_val.get("midYearSurvival").is_some());

    let adopted = AdoptedStrategies {
        spia: Some(AdoptedSpiaStrategy {
            enabled: true,
            purchase_age: 65,
            annuity_share: 0.25,
            survivor_pct: 0.75,
            cola_mode: ColaMode::RealCpi,
            period_certain_years: 10,
            insurer_load: 0.05,
            funding_order: FundingOrder::TradFirst,
            primary_sex: None,
            partner_sex: None,
            primary_health_multiplier: None,
            partner_health_multiplier: None,
        }),
        social_security: Some(AdoptedSocialSecurityStrategy {
            enabled: true,
            primary_claim_age: 70,
            partner_claim_age: Some(67),
            primary_pia_monthly: 3_400.0,
            partner_pia_monthly: 2_200.0,
        }),
        roth_conversion: Some(AdoptedRothConversionStrategy {
            enabled: true,
            target_bracket_rate_pct: 22.0,
            start_age: 62,
            end_age: 72,
            pay_tax_from_taxable: true,
            avoid_irmaa_cliff: true,
        }),
        contribution_mix: None,
    };
    let adopted_val = serde_json::to_value(&adopted).unwrap();
    assert!(adopted_val["socialSecurity"]["primaryClaimAge"].is_number());
    assert!(adopted_val["rothConversion"]["avoidIrmaaCliff"].is_boolean());
    let round_trip: AdoptedStrategies = serde_json::from_value(adopted_val).unwrap();
    assert_eq!(round_trip, adopted);

    let cfg: TaxConfig =
        serde_json::from_str(r#"{"regimeMode":"flat","includeRmd":false}"#).unwrap();
    assert_eq!(cfg.regime_mode, TaxRegimeMode::Flat);
    assert!(!cfg.include_rmd);

    let bal = AccountBalances::single(AccountType::Taxable, 250_000.0);
    assert_eq!(bal.primary_account_type(), AccountType::Taxable);
    assert!(bal.validate().is_ok());
}

#[test]
fn proportional_hazard_identity_and_validation_bounds_hold() {
    for age in [40, 65, 80, 100] {
        let q1 = annual_qx_at_age(age, Sex::Male, MortalityBasis::GeneralPop, 1.0).unwrap();
        let h = 0.72;
        let qh = annual_qx_at_age(age, Sex::Male, MortalityBasis::GeneralPop, h).unwrap();
        let expected = 1.0 - (1.0 - q1).powf(h);
        assert!((qh - expected).abs() < 1e-12);
    }

    assert!(annual_qx_at_age(39, Sex::Male, MortalityBasis::GeneralPop, 1.0).is_err());
    assert!(annual_qx_at_age(116, Sex::Male, MortalityBasis::GeneralPop, 1.0).is_err());
    assert!(survival_curve(65, Sex::Male, MortalityBasis::GeneralPop, 0.10).is_err());
    assert!(survival_curve(65, Sex::Male, MortalityBasis::GeneralPop, 4.0).is_err());
    assert!(survival_curve(90, Sex::Male, MortalityBasis::GeneralPop, 1.0).is_err());
    assert!(survival_curve(65, Sex::Male, MortalityBasis::GeneralPop, f64::NAN).is_err());
}

#[test]
fn joint_survival_and_pv_algebraic_identities_hold_to_1e_12() {
    let c1 = survival_curve(65, Sex::Male, MortalityBasis::Annuitant, 0.80).unwrap();
    let c2 = survival_curve(62, Sex::Female, MortalityBasis::Annuitant, 0.75).unwrap();
    let joint = joint_survival_from_curves(&c1, &c2);

    assert_eq!(joint.year_offsets.len(), c2.survival.len());
    assert_eq!(joint.s_joint_first[0], 1.0);
    assert_eq!(joint.s_joint_last[0], 1.0);
    assert_eq!(*joint.s_joint_last.last().unwrap(), 0.0);

    for t in 0..joint.year_offsets.len() {
        let sum = joint.s_joint_first[t] + joint.s_only_primary[t] + joint.s_only_partner[t];
        assert!((sum - joint.s_joint_last[t]).abs() < 1e-12);
    }
    let death_sum: f64 = joint.last_survivor_death_probs.iter().sum();
    assert!((death_sum - 1.0).abs() < 1e-12);

    // Exact actuarial identity: e_first + e_last == e_1 + e_2.
    assert!(
        ((joint.first_to_die_life_expectancy + joint.last_survivor_life_expectancy)
            - (c1.life_expectancy + c2.life_expectancy))
            .abs()
            < 1e-12
    );

    let pv_c1 = single_annuity_pv_factor(&c1, 0.02, 0.0225, ColaMode::RealCpi, 0).unwrap();
    let pv_c2 = single_annuity_pv_factor(&c2, 0.02, 0.0225, ColaMode::RealCpi, 0).unwrap();
    let pv_p_0 = joint_annuity_pv_factor(
        &joint,
        0.0,
        SurvivorReductionRule::PrimaryDeathOnly,
        0.02,
        0.0225,
        ColaMode::RealCpi,
        0,
    )
    .unwrap();
    let pv_50_sym = joint_annuity_pv_factor(
        &joint,
        0.50,
        SurvivorReductionRule::EitherDeath,
        0.02,
        0.0225,
        ColaMode::RealCpi,
        0,
    )
    .unwrap();
    let pv_100_sym = joint_annuity_pv_factor(
        &joint,
        1.00,
        SurvivorReductionRule::EitherDeath,
        0.02,
        0.0225,
        ColaMode::RealCpi,
        0,
    )
    .unwrap();
    let pv_100_prim = joint_annuity_pv_factor(
        &joint,
        1.00,
        SurvivorReductionRule::PrimaryDeathOnly,
        0.02,
        0.0225,
        ColaMode::RealCpi,
        0,
    )
    .unwrap();

    assert!((pv_p_0 - pv_c1).abs() < 1e-12);
    assert!((pv_50_sym - 0.5 * (pv_c1 + pv_c2)).abs() < 1e-12);
    assert!((pv_100_sym - pv_100_prim).abs() < 1e-12);
}

#[test]
fn decision_engine_src_is_strictly_pure_zero_io() {
    let src_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let forbidden = [
        "std::fs",
        "std::net",
        "std::process",
        "std::env",
        "SystemTime",
        "Instant::now",
        "File::open",
        "File::create",
    ];

    fn check_dir(dir: &Path, forbidden: &[&str], violations: &mut Vec<String>) {
        for entry in fs::read_dir(dir).expect("read src dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                check_dir(&path, forbidden, violations);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                let text = fs::read_to_string(&path).expect("read rs file");
                for token in forbidden {
                    if text.contains(token) {
                        violations.push(format!("{}: forbidden token `{token}`", path.display()));
                    }
                }
            }
        }
    }

    let mut violations = Vec::new();
    check_dir(&src_root, &forbidden, &mut violations);
    assert!(
        violations.is_empty(),
        "Pure decision-engine crate must contain zero I/O:\n{}",
        violations.join("\n")
    );
}
