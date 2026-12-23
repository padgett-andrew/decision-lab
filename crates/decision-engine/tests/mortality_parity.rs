//! Golden-regression parity tests against Python `spia_annuities/mortality.py`
//! (`tests/fixtures/spia_golden.json`) plus architectural purity & serde contract tests.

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

const GOLDEN_JSON: &str = include_str!("fixtures/spia_golden.json");
const MORTALITY_TOL: f64 = 1e-9;

#[derive(Debug, Deserialize)]
struct GoldenFixture {
    fixture_version: String,
    mortality_cases: MortalityCases,
    pricing_cases: PricingCases,
}

#[derive(Debug, Deserialize)]
struct MortalityCases {
    anchors: MortalityAnchors,
    qx_probes: Vec<QxProbe>,
    curves: Vec<PythonSurvivalCurve>,
}

#[derive(Debug, Deserialize)]
struct QxProbe {
    age: u16,
    sex: Sex,
    basis: MortalityBasis,
    health_multiplier: f64,
    qx: f64,
}

#[derive(Debug, Deserialize)]
struct PythonSurvivalCurve {
    purchase_age: u16,
    sex: Sex,
    basis: MortalityBasis,
    health_multiplier: f64,
    ages: Vec<u16>,
    qx: Vec<f64>,
    survival: Vec<f64>,
    mid_year_survival: Vec<f64>,
    death_probs: Vec<f64>,
    life_expectancy: f64,
    prob_survive_85: f64,
    prob_survive_90: f64,
    prob_survive_95: f64,
    median_remaining_years: f64,
}

#[derive(Debug, Deserialize)]
struct PricingCases {
    cases: Vec<PricingCase>,
}

#[derive(Debug, Deserialize)]
struct PricingCase {
    case_id: String,
    params: PythonSpiaParams,
    pv_pop: f64,
    pv_ann: f64,
    pv_buyer: f64,
}

#[derive(Debug, Deserialize)]
struct PythonSpiaParams {
    purchase_age: u16,
    sex: Sex,
    real_rate: f64,
    inflation_rate: f64,
    cola_mode: ColaMode,
    period_certain_years: u16,
    health_multiplier: f64,
}

fn load_golden() -> GoldenFixture {
    serde_json::from_str(GOLDEN_JSON).expect("spia_golden.json must deserialize cleanly")
}

fn assert_vec_close(label: &str, actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: length mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        assert!(
            diff < tol,
            "{label}[{idx}]: actual={a:.15}, expected={e:.15}, diff={diff:.3e} >= {tol:.1e}"
        );
    }
}

#[test]
fn golden_anchors_match_python_identically() {
    let golden = load_golden();
    assert_eq!(golden.fixture_version, "1.0.0");
    let rust_anchors = default_mortality_anchors();
    assert_eq!(rust_anchors, golden.mortality_cases.anchors);
}

#[test]
fn golden_annual_qx_probes_match_python_to_1e_9() {
    let golden = load_golden();
    assert!(
        golden.mortality_cases.qx_probes.len() >= 400,
        "expected comprehensive qx probe matrix"
    );
    for probe in &golden.mortality_cases.qx_probes {
        let actual = annual_qx_at_age(probe.age, probe.sex, probe.basis, probe.health_multiplier)
            .expect("probe input should be valid");
        let diff = (actual - probe.qx).abs();
        assert!(
            diff < MORTALITY_TOL,
            "qx mismatch for age={} sex={:?} basis={:?} mult={}: actual={actual:.15} expected={:.15} diff={diff:.3e}",
            probe.age,
            probe.sex,
            probe.basis,
            probe.health_multiplier,
            probe.qx
        );
    }
}

#[test]
fn golden_survival_curves_match_python_to_1e_9() {
    let golden = load_golden();
    assert!(
        golden.mortality_cases.curves.len() >= 15,
        "expected comprehensive survival curve suite"
    );
    for expected in &golden.mortality_cases.curves {
        let actual = survival_curve(
            expected.purchase_age,
            expected.sex,
            expected.basis,
            expected.health_multiplier,
        )
        .expect("golden curve params should be valid");

        let tag = format!(
            "age={} sex={:?} basis={:?} mult={}",
            expected.purchase_age, expected.sex, expected.basis, expected.health_multiplier
        );
        assert_eq!(actual.ages, expected.ages, "{tag}: ages mismatch");
        assert_vec_close(
            &format!("{tag}.qx"),
            &actual.qx,
            &expected.qx,
            MORTALITY_TOL,
        );
        assert_vec_close(
            &format!("{tag}.survival"),
            &actual.survival,
            &expected.survival,
            MORTALITY_TOL,
        );
        assert_vec_close(
            &format!("{tag}.mid_year_survival"),
            &actual.mid_year_survival,
            &expected.mid_year_survival,
            MORTALITY_TOL,
        );
        assert_vec_close(
            &format!("{tag}.death_probs"),
            &actual.death_probs,
            &expected.death_probs,
            MORTALITY_TOL,
        );

        for (field, a, e) in [
            (
                "life_expectancy",
                actual.life_expectancy,
                expected.life_expectancy,
            ),
            (
                "prob_survive_85",
                actual.prob_survive_85,
                expected.prob_survive_85,
            ),
            (
                "prob_survive_90",
                actual.prob_survive_90,
                expected.prob_survive_90,
            ),
            (
                "prob_survive_95",
                actual.prob_survive_95,
                expected.prob_survive_95,
            ),
            (
                "median_remaining_years",
                actual.median_remaining_years,
                expected.median_remaining_years,
            ),
        ] {
            let diff = (a - e).abs();
            assert!(
                diff < MORTALITY_TOL,
                "{tag}.{field}: actual={a:.15}, expected={e:.15}, diff={diff:.3e}"
            );
        }

        assert_eq!(survival_prob_at_age(&actual, expected.purchase_age), 1.0);
        assert!(
            (survival_prob_at_age(&actual, 85) - expected.prob_survive_85).abs() < MORTALITY_TOL
        );
        assert_eq!(survival_prob_at_age(&actual, 120), 0.0);
    }
}

#[test]
fn golden_single_annuity_pv_factors_match_python_to_1e_9() {
    let golden = load_golden();
    assert!(golden.pricing_cases.cases.len() >= 15);
    for case in &golden.pricing_cases.cases {
        let p = &case.params;
        let c_pop = survival_curve(p.purchase_age, p.sex, MortalityBasis::GeneralPop, 1.0).unwrap();
        let c_ann = survival_curve(p.purchase_age, p.sex, MortalityBasis::Annuitant, 1.0).unwrap();
        let c_buyer = survival_curve(
            p.purchase_age,
            p.sex,
            MortalityBasis::GeneralPop,
            p.health_multiplier,
        )
        .unwrap();

        let pv_pop = single_annuity_pv_factor(
            &c_pop,
            p.real_rate,
            p.inflation_rate,
            p.cola_mode,
            p.period_certain_years,
        )
        .unwrap();
        let pv_ann = single_annuity_pv_factor(
            &c_ann,
            p.real_rate,
            p.inflation_rate,
            p.cola_mode,
            p.period_certain_years,
        )
        .unwrap();
        let pv_buyer = single_annuity_pv_factor(
            &c_buyer,
            p.real_rate,
            p.inflation_rate,
            p.cola_mode,
            p.period_certain_years,
        )
        .unwrap();

        for (label, a, e) in [
            ("pv_pop", pv_pop, case.pv_pop),
            ("pv_ann", pv_ann, case.pv_ann),
            ("pv_buyer", pv_buyer, case.pv_buyer),
        ] {
            let diff = (a - e).abs();
            assert!(
                diff < MORTALITY_TOL,
                "{}.{label}: actual={a:.15}, expected={e:.15}, diff={diff:.3e}",
                case.case_id
            );
        }
    }
}

#[test]
fn couples_joint_and_survivor_market_payouts_and_period_certain_behave_monotonically() {
    let joint = joint_survival_curve(
        65,
        Sex::Male,
        0.85,
        62,
        Sex::Female,
        0.75,
        MortalityBasis::Annuitant,
    )
    .expect("valid couple ages");

    // 50%, 75%, 100% survivor PV factors strictly increase, so fair payout rates strictly decrease.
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

    assert!(pv_50 > 15.0 && pv_50 < pv_75);
    assert!(pv_75 < pv_100);
    assert!(pv_100 < pv_100_pc10);
    assert!(joint.prob_last_survivor_primary_85 > 0.85);
    assert!(joint.prob_last_survivor_primary_90 > 0.65);
    assert!(joint.median_last_survivor_years > 25.0);
}

#[test]
fn serde_wire_contracts_match_cross_repo_conventions() {
    // Enum exact string checks
    assert_eq!(serde_json::to_string(&Sex::Male).unwrap(), r#""male""#);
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
        serde_json::to_string(&StrategyId::Equities100).unwrap(),
        r#""equities_100""#
    );
    assert_eq!(
        serde_json::to_string(&StrategyId::SelfInsure6040).unwrap(),
        r#""self_insure_60_40""#
    );

    // FilingStatus & TaxRegimeMode accept uppercase PostgreSQL aliases
    let fs_upper: FilingStatus = serde_json::from_str(r#""MFJ""#).unwrap();
    assert_eq!(fs_upper, FilingStatus::Mfj);
    let tr_upper: TaxRegimeMode = serde_json::from_str(r#""PROGRESSIVE""#).unwrap();
    assert_eq!(tr_upper, TaxRegimeMode::Progressive);

    // AdoptedStrategies round-trip in camelCase matching blueprint Section 4.1
    let adopted = AdoptedStrategies {
        spia: Some(AdoptedSpiaStrategy {
            enabled: true,
            purchase_age: 65,
            annuity_share: 0.30,
            survivor_pct: 0.75,
            cola_mode: ColaMode::RealCpi,
            period_certain_years: 10,
            insurer_load: 0.05,
            funding_order: FundingOrder::Optimal,
            primary_sex: Some(Sex::Male),
            partner_sex: Some(Sex::Female),
            primary_health_multiplier: Some(0.85),
            partner_health_multiplier: Some(0.75),
        }),
        social_security: Some(AdoptedSocialSecurityStrategy {
            enabled: true,
            primary_claim_age: 70,
            partner_claim_age: Some(67),
            primary_pia_monthly: 3200.0,
            partner_pia_monthly: 2400.0,
        }),
        roth_conversion: Some(AdoptedRothConversionStrategy {
            enabled: true,
            target_bracket_rate_pct: 22.0,
            start_age: 60,
            end_age: 72,
            pay_tax_from_taxable: true,
            avoid_irmaa_cliff: true,
        }),
        contribution_mix: None,
    };
    let json = serde_json::to_value(&adopted).unwrap();
    assert_eq!(json["spia"]["purchaseAge"], 65);
    assert_eq!(json["spia"]["survivorPct"], 0.75);
    assert_eq!(json["socialSecurity"]["primaryClaimAge"], 70);
    assert_eq!(json["rothConversion"]["avoidIrmaaCliff"], true);
    let decoded: AdoptedStrategies = serde_json::from_value(json).unwrap();
    assert_eq!(decoded, adopted);

    // TaxConfig defaults work cleanly on empty JSON object and accept alias `mode`
    let cfg: TaxConfig = serde_json::from_str(r#"{"mode":"FLAT","enableRmd":false}"#).unwrap();
    assert_eq!(cfg.filing_status, FilingStatus::Single);
    assert_eq!(cfg.regime_mode, TaxRegimeMode::Flat);
    assert!(cfg.include_niit);
    assert!(cfg.include_irmaa);
    assert!(!cfg.include_rmd);

    // AccountBalances helper behavior
    let bal = AccountBalances {
        traditional: 0.0,
        taxable: 120_000.0,
        roth: 80_000.0,
    };
    assert_eq!(bal.total(), 200_000.0);
    assert_eq!(bal.primary_account_type(), AccountType::Taxable);
    assert!(bal.validate().is_ok());
}

#[test]
fn proportional_hazard_identity_and_validation_bounds_hold() {
    let base = survival_curve(65, Sex::Male, MortalityBasis::GeneralPop, 1.0).unwrap();
    let healthy = survival_curve(65, Sex::Male, MortalityBasis::GeneralPop, 0.70).unwrap();
    for (&s_base, &s_h) in base.survival.iter().zip(&healthy.survival) {
        let expected = s_base.powf(0.70);
        assert!(
            (s_h - expected).abs() < 1e-12,
            "expected {expected}, got {s_h}"
        );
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
