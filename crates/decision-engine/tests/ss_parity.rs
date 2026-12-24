//! Social Security Claiming & Bridge Lab regression, statutory FRA=67 curve,
//! IRS provisional-income taxation, and couples spousal/survivor invariant tests.

use decision_engine::mortality::survival_curve;
use decision_engine::social_security::{
    build_ss_claiming_table, compare_ss_delay_to_spia, evaluate_social_security_bridge,
    evaluate_social_security_lab, infer_pia_from_benefit, spousal_benefit_factor,
    ss_benefit_factor, taxable_social_security_amount, tips_ladder_pv_factor, BridgeFundingMode,
    PartnerSsInput, SocialSecurityBridgeResult, SocialSecurityLabInput,
};
use decision_engine::types::{FilingStatus, MortalityBasis, Sex};
use serde::Deserialize;

const REGRESSION_JSON: &str = include_str!("fixtures/actuarial_regression.json");
const PARITY_TOL: f64 = 1e-9;

#[derive(Debug, Deserialize)]
struct RegressionFixture {
    ss_bridge_default: SsBridgeCheckpoint,
}

#[derive(Debug, Deserialize)]
struct SsBridgeCheckpoint {
    bridge_tips_cost_at_67: f64,
    mwr_delay_general_pop: f64,
    mwr_delay_healthy: f64,
    mwr_delay_female: f64,
    breakeven_age_pv: f64,
    claiming_options: Vec<SsOptionCheckpoint>,
}

#[derive(Debug, Deserialize)]
struct SsOptionCheckpoint {
    claim_age: u16,
    benefit_factor: f64,
    annual_real_benefit: f64,
    pv_at_62_healthy: f64,
}

fn load_fixture() -> RegressionFixture {
    serde_json::from_str(REGRESSION_JSON).expect("actuarial_regression.json must deserialize")
}

fn assert_close(label: &str, actual: f64, expected: f64, tol: f64) {
    let diff = (actual - expected).abs();
    assert!(
        diff < tol,
        "{label}: actual={actual:.15}, expected={expected:.15}, diff={diff:.3e} >= {tol:.1e}"
    );
}

fn single_input(claim_age: u16) -> SocialSecurityLabInput {
    SocialSecurityLabInput {
        current_age: 60,
        target_retirement_age: 62,
        primary_claim_age: claim_age,
        primary_pia_monthly: 2_500.0,
        primary_sex: Sex::Unisex,
        primary_health_multiplier: 0.70,
        partner: None,
        real_rate: 0.02,
        portfolio_real_return: 0.05,
        bridge_funding_mode: BridgeFundingMode::TreasuryLadder,
        marginal_tax_rate: 0.0,
        state_tax_rate: 0.0,
        state_taxes_social_security: false,
        filing_status: Some(FilingStatus::Single),
        other_taxable_income: 40_000.0,
        benefit_cut_rate: 0.0,
        benefit_cut_start_age: None,
        tax_config: None,
    }
}

#[test]
fn statutory_benefit_factors_and_pia_inference_match_ssa_fra_67_curve() {
    let expected_worker = [
        (62u32, 0.70),
        (63, 0.75),
        (64, 0.80),
        (65, 13.0 / 15.0),
        (66, 14.0 / 15.0),
        (67, 1.00),
        (68, 1.08),
        (69, 1.16),
        (70, 1.24),
    ];
    for (age, factor) in expected_worker {
        assert_close(
            &format!("worker[{age}]"),
            ss_benefit_factor(age),
            factor,
            1e-12,
        );
        let est = 3_200.0 * factor;
        assert_close(
            &format!("infer_pia[{age}]"),
            infer_pia_from_benefit(est, age),
            3_200.0,
            1e-9,
        );
    }
    assert_eq!(ss_benefit_factor(60), 0.70);
    assert_eq!(ss_benefit_factor(75), 1.24);
    assert_eq!(infer_pia_from_benefit(0.0, 67), 0.0);
    assert_eq!(infer_pia_from_benefit(-500.0, 67), 0.0);
    assert_eq!(infer_pia_from_benefit(f64::NAN, 67), 0.0);

    // Exact SSA spousal early-claim curve (50% of higher PIA at 67 -> 32.5% at 62; zero DRC past 67)
    let expected_spousal = [
        (62u32, 0.65),
        (63, 0.70),
        (64, 0.75),
        (65, 5.0 / 6.0),
        (66, 11.0 / 12.0),
        (67, 1.00),
        (68, 1.00),
        (70, 1.00),
    ];
    for (age, factor) in expected_spousal {
        assert_close(
            &format!("spousal[{age}]"),
            spousal_benefit_factor(age),
            factor,
            1e-12,
        );
    }
    assert_close(
        "spousal_pct_at_62",
        0.50 * spousal_benefit_factor(62),
        0.325,
        1e-12,
    );
}

#[test]
fn ss_bridge_regression_checkpoints_and_9_age_table_hold() {
    let fixture = load_fixture();
    let exp = &fixture.ss_bridge_default;

    let default_res =
        compare_ss_delay_to_spia(30_000.0, 0.02, 0.0225, 0.05, None).expect("default case");
    let alias_res =
        evaluate_social_security_bridge(30_000.0, 0.02, 0.0225, 0.05, None).expect("alias case");
    assert_eq!(default_res, alias_res);

    assert_close(
        "bridge_tips_cost_at_67",
        default_res.bridge_tips_cost_at_67,
        exp.bridge_tips_cost_at_67,
        PARITY_TOL,
    );
    assert_close(
        "mwr_delay_general_pop",
        default_res.mwr_delay_general_pop,
        exp.mwr_delay_general_pop,
        PARITY_TOL,
    );
    assert_close(
        "mwr_delay_healthy",
        default_res.mwr_delay_healthy,
        exp.mwr_delay_healthy,
        PARITY_TOL,
    );
    assert_close(
        "mwr_delay_female",
        default_res.mwr_delay_female,
        exp.mwr_delay_female,
        PARITY_TOL,
    );
    assert_close(
        "breakeven_age_pv",
        default_res.breakeven_age_pv,
        exp.breakeven_age_pv,
        PARITY_TOL,
    );
    assert_eq!(
        default_res.claiming_options.len(),
        exp.claiming_options.len()
    );
    for (a, e) in default_res
        .claiming_options
        .iter()
        .zip(&exp.claiming_options)
    {
        assert_eq!(a.claim_age, e.claim_age);
        assert_close("factor", a.benefit_factor, e.benefit_factor, PARITY_TOL);
        assert_close(
            "annual",
            a.annual_real_benefit,
            e.annual_real_benefit,
            PARITY_TOL,
        );
        assert_close(
            "pv_healthy",
            a.pv_at_62_healthy,
            e.pv_at_62_healthy,
            PARITY_TOL,
        );
    }

    // Delaying SS beats private age-70 real SPIA for both general pop and healthy retirees.
    assert!(default_res.mwr_delay_general_pop > default_res.mwr_private_real_spia_general_pop);
    assert!(default_res.mwr_delay_healthy > default_res.mwr_private_real_spia_healthy);

    let all_ages: Vec<u16> = (62..=70).collect();
    let table = build_ss_claiming_table(30_000.0, 0.02, &all_ages, None).expect("9-age table");
    assert_eq!(table.len(), 9);
    for pair in table.windows(2) {
        assert!(pair[1].annual_real_benefit > pair[0].annual_real_benefit);
    }
    assert_close(
        "table[67].pv_healthy",
        table[5].pv_at_62_healthy,
        default_res.claiming_options[1].pv_at_62_healthy,
        PARITY_TOL,
    );
}

#[test]
fn irs_provisional_income_social_security_taxation_tiers_are_exact() {
    // Single ($25k / $34k)
    assert_close(
        "single_0pct",
        taxable_social_security_amount(20_000.0, 10_000.0, FilingStatus::Single),
        0.0,
        1e-9,
    );
    assert_close(
        "single_50pct_zone",
        taxable_social_security_amount(20_000.0, 20_000.0, FilingStatus::Single),
        2_500.0,
        1e-9,
    );
    assert_close(
        "single_85pct_zone",
        taxable_social_security_amount(20_000.0, 30_000.0, FilingStatus::Single),
        9_600.0,
        1e-9,
    );
    assert_close(
        "single_85pct_cap",
        taxable_social_security_amount(30_000.0, 80_000.0, FilingStatus::Single),
        25_500.0,
        1e-9,
    );
    // Low-SS IRS Line 14 edge case: 0.5*ss_gross ($2,000) < 0.5*(34k-25k) ($4,500)
    assert_close(
        "single_low_ss_cap",
        taxable_social_security_amount(4_000.0, 34_000.0, FilingStatus::Single),
        3_400.0,
        1e-9,
    );

    // MFJ ($32k / $44k)
    assert_close(
        "mfj_0pct",
        taxable_social_security_amount(24_000.0, 20_000.0, FilingStatus::Mfj),
        0.0,
        1e-9,
    );
    assert_close(
        "mfj_50pct_zone",
        taxable_social_security_amount(30_000.0, 25_000.0, FilingStatus::Mfj),
        4_000.0,
        1e-9,
    );
    assert_close(
        "mfj_85pct_zone",
        taxable_social_security_amount(50_000.0, 60_000.0, FilingStatus::Mfj),
        40_850.0,
        1e-9,
    );
    assert_close(
        "mfj_85pct_cap",
        taxable_social_security_amount(50_000.0, 100_000.0, FilingStatus::Mfj),
        42_500.0,
        1e-9,
    );
}

#[test]
fn single_life_lab_matches_regression_pv_exact_breakevens_and_health_sensitivity() {
    let fixture = load_fixture();
    let res70 = evaluate_social_security_lab(&single_input(70), None).expect("single 70");

    assert!(!res70.is_couple);
    assert_eq!(res70.selected_primary_age, 70);
    assert_eq!(res70.selected_partner_age, None);
    assert_eq!(res70.optimal_primary_age, 70);
    assert_eq!(res70.optimal_partner_age, None);
    assert_eq!(res70.age_grid.len(), 9);
    assert_eq!(res70.age_grid.iter().filter(|e| e.is_optimal).count(), 1);
    assert_eq!(res70.cumulative_series.len(), 34); // ages 62..=95
    assert_eq!(res70.cumulative_series[0].age, 62);
    assert_eq!(res70.cumulative_series[33].age, 95);

    let opts = &fixture.ss_bridge_default.claiming_options;
    assert_close(
        "single_base62_pv",
        res70.baseline_62_expected_pv,
        opts[0].pv_at_62_healthy,
        PARITY_TOL,
    );
    assert_close(
        "single_base67_pv",
        res70.baseline_67_expected_pv,
        opts[1].pv_at_62_healthy,
        PARITY_TOL,
    );
    assert_close(
        "single_sel70_pv",
        res70.selected_expected_pv,
        opts[2].pv_at_62_healthy,
        PARITY_TOL,
    );
    // Exact undiscounted cumulative real benefits through age 85 & 90.
    assert_close(
        "single_cum_85_62",
        res70.cumulative_series[23].claim_62,
        opts[0].annual_real_benefit * 23.0,
        PARITY_TOL,
    );
    assert_close(
        "single_cum_85_67",
        res70.cumulative_series[23].claim_67,
        opts[1].annual_real_benefit * 18.0,
        PARITY_TOL,
    );
    assert_close(
        "single_cum_85_70",
        res70.cumulative_series[23].selected,
        opts[2].annual_real_benefit * 15.0,
        PARITY_TOL,
    );
    assert_close(
        "single_cum_90_70",
        res70.cumulative_series[28].selected,
        opts[2].annual_real_benefit * 20.0,
        PARITY_TOL,
    );

    // Exact real break-even: 70 + (8 * 0.70) / (1.24 - 0.70) = 80.37037037...
    let be70 = res70.breakeven_age_vs_62.expect("70 vs 62 has breakeven");
    assert_close("be_70_vs_62", be70, 70.0 + 5.60 / 0.54, 1e-6);
    let curve = survival_curve(62, Sex::Unisex, MortalityBasis::GeneralPop, 0.70).unwrap();
    let lo = (be70.floor() as usize) - 62;
    let frac = be70 - be70.floor();
    let expected_surv = (1.0 - frac) * curve.survival[lo] + frac * curve.survival[lo + 1];
    assert_close(
        "prob_surv_be70",
        res70.prob_survive_breakeven.unwrap(),
        expected_surv,
        1e-9,
    );

    // Claim 67 vs 62 break-even: 67 + (5 * 0.70) / (1.00 - 0.70) = 78.666667
    let res67 = evaluate_social_security_lab(&single_input(67), None).expect("single 67");
    assert_close(
        "be_67_vs_62",
        res67.breakeven_age_vs_62.unwrap(),
        67.0 + 3.50 / 0.30,
        1e-6,
    );

    // Claim 62 vs 62 -> no break-even, zero gain
    let res62 = evaluate_social_security_lab(&single_input(62), None).expect("single 62");
    assert_eq!(res62.breakeven_age_vs_62, None);
    assert_eq!(res62.prob_survive_breakeven, None);
    assert_close("pv_gain_62", res62.pv_gain_vs_62, 0.0, 1e-12);

    // Poor health (2.50x mortality) flips optimal claiming age to 62
    let mut poor_health = single_input(70);
    poor_health.primary_health_multiplier = 2.50;
    let res_poor = evaluate_social_security_lab(&poor_health, None).expect("poor health");
    assert_eq!(res_poor.optimal_primary_age, 62);
    assert!(res_poor.pv_gain_vs_62 < 0.0);
}

#[test]
fn couples_spousal_top_up_survivor_step_up_split_strategy_and_symmetry() {
    // 1. Asymmetric couple: Primary $3,500 PIA, Partner $1,000 PIA, both 62, healthy 0.80
    let mut inp = SocialSecurityLabInput {
        current_age: 62,
        target_retirement_age: 62,
        primary_claim_age: 62,
        primary_pia_monthly: 3_500.0,
        primary_sex: Sex::Male,
        primary_health_multiplier: 0.80,
        partner: Some(PartnerSsInput {
            current_age: 62,
            claim_age: 62,
            pia_monthly: 1_000.0,
            sex: Sex::Female,
            health_multiplier: 0.80,
        }),
        real_rate: 0.02,
        portfolio_real_return: 0.05,
        bridge_funding_mode: BridgeFundingMode::TreasuryLadder,
        marginal_tax_rate: 0.0,
        state_tax_rate: 0.0,
        state_taxes_social_security: false,
        filing_status: Some(FilingStatus::Mfj),
        other_taxable_income: 40_000.0,
        benefit_cut_rate: 0.0,
        benefit_cut_start_age: None,
        tax_config: None,
    };

    // Both claim 62: Partner excess = (1750 - 1000) * 0.65 = 487.50 -> Partner = 700 + 487.50 = 1187.50
    let both_62 = evaluate_social_security_lab(&inp, None).expect("couple both 62");
    assert!(both_62.is_couple);
    assert_eq!(both_62.age_grid.len(), 16);
    assert_eq!(both_62.age_grid.iter().filter(|e| e.is_optimal).count(), 1);
    assert_close(
        "both62_primary_mo",
        both_62.primary_monthly_benefit,
        2_450.0,
        1e-9,
    );
    assert_close(
        "both62_spousal_top_up",
        both_62.spousal_top_up_monthly,
        487.50,
        1e-9,
    );
    assert_close(
        "both62_partner_mo",
        both_62.partner_monthly_benefit,
        1_187.50,
        1e-9,
    );
    assert_close(
        "both62_survivor_mo",
        both_62.survivor_monthly_benefit,
        2_450.0,
        1e-9,
    );

    // Classic split strategy: Primary delays to 70, Partner claims at 62
    // When Primary claims at 70, Partner is 70 (>= 67), so spousal top-up is unreduced $750 -> $1,450/mo!
    inp.primary_claim_age = 70;
    let split = evaluate_social_security_lab(&inp, None).expect("couple split 70/62");
    assert_close(
        "split_primary_mo",
        split.primary_monthly_benefit,
        4_340.0,
        1e-9,
    );
    assert_close(
        "split_spousal_top_up",
        split.spousal_top_up_monthly,
        750.0,
        1e-9,
    );
    assert_close(
        "split_partner_mo",
        split.partner_monthly_benefit,
        1_450.0,
        1e-9,
    );
    assert_close(
        "split_survivor_mo",
        split.survivor_monthly_benefit,
        4_340.0,
        1e-9,
    );
    assert_close(
        "split_survivor_gain",
        split.survivor_monthly_gain_vs_62,
        1_890.0,
        1e-9,
    );

    // Higher earner MUST optimally delay to 70, while lower earner claims earlier (< 70)
    assert_eq!(split.optimal_primary_age, 70);
    assert!(split.optimal_partner_age.unwrap() < 70);
    assert!(split.pv_gain_vs_62 > 80_000.0);

    // Compare against both-70: split 70/62 strictly beats both-70 for this asymmetric couple
    inp.partner.as_mut().unwrap().claim_age = 70;
    let both_70 = evaluate_social_security_lab(&inp, None).expect("couple both 70");
    assert!(split.selected_expected_pv > both_70.selected_expected_pv);
    // Partner at 70 own DRC = 1240, capped at 50% of 3500 = 1750 -> top-up = 510, total = 1750
    assert_close(
        "both70_partner_total",
        both_70.partner_monthly_benefit,
        1_750.0,
        1e-9,
    );
    assert_close(
        "both70_spousal_top_up",
        both_70.spousal_top_up_monthly,
        510.0,
        1e-9,
    );

    // 2. Zero-PIA partner: 62 gives 32.5%, 67 gives 50%, 70 gives 50% (no DRC -> dominated by 67)
    let mut zero_partner = inp.clone();
    zero_partner.primary_claim_age = 62;
    zero_partner.partner.as_mut().unwrap().pia_monthly = 0.0;
    zero_partner.partner.as_mut().unwrap().claim_age = 62;
    let zp62 = evaluate_social_security_lab(&zero_partner, None).unwrap();
    assert_close(
        "zero_pia_62",
        zp62.partner_monthly_benefit,
        3_500.0 * 0.325,
        1e-9,
    );
    zero_partner.partner.as_mut().unwrap().claim_age = 67;
    let zp67 = evaluate_social_security_lab(&zero_partner, None).unwrap();
    assert_close("zero_pia_67", zp67.partner_monthly_benefit, 1_750.0, 1e-9);
    zero_partner.partner.as_mut().unwrap().claim_age = 70;
    let zp70 = evaluate_social_security_lab(&zero_partner, None).unwrap();
    assert_close("zero_pia_70", zp70.partner_monthly_benefit, 1_750.0, 1e-9);
    assert!(zp67.selected_expected_pv > zp70.selected_expected_pv);

    // Couples PV with 0-PIA partner strictly exceeds single-life PV (spousal + survivor value)
    let mut single_equiv = zero_partner.clone();
    single_equiv.partner = None;
    let single_res = evaluate_social_security_lab(&single_equiv, None).unwrap();
    assert!(zp67.selected_expected_pv > single_res.selected_expected_pv * 1.4);

    // 3. Exact Primary <-> Partner swap symmetry (with age gap!)
    let mut asym_a = SocialSecurityLabInput {
        current_age: 64,
        target_retirement_age: 64,
        primary_claim_age: 70,
        primary_pia_monthly: 3_400.0,
        primary_sex: Sex::Male,
        primary_health_multiplier: 0.85,
        partner: Some(PartnerSsInput {
            current_age: 60,
            claim_age: 64,
            pia_monthly: 1_200.0,
            sex: Sex::Female,
            health_multiplier: 0.75,
        }),
        real_rate: 0.02,
        portfolio_real_return: 0.05,
        bridge_funding_mode: BridgeFundingMode::Portfolio,
        marginal_tax_rate: 0.22,
        state_tax_rate: 0.05,
        state_taxes_social_security: true,
        filing_status: Some(FilingStatus::Mfj),
        other_taxable_income: 50_000.0,
        benefit_cut_rate: 0.0,
        benefit_cut_start_age: None,
        tax_config: None,
    };
    let res_a = evaluate_social_security_lab(&asym_a, None).unwrap();
    let asym_b = SocialSecurityLabInput {
        current_age: 60,
        target_retirement_age: 60,
        primary_claim_age: 64,
        primary_pia_monthly: 1_200.0,
        primary_sex: Sex::Female,
        primary_health_multiplier: 0.75,
        partner: Some(PartnerSsInput {
            current_age: 64,
            claim_age: 70,
            pia_monthly: 3_400.0,
            sex: Sex::Male,
            health_multiplier: 0.85,
        }),
        ..asym_a.clone()
    };
    let res_b = evaluate_social_security_lab(&asym_b, None).unwrap();
    assert_close(
        "sym_selected_pv",
        res_a.selected_expected_pv,
        res_b.selected_expected_pv,
        1e-6,
    );
    assert_close(
        "sym_optimal_pv",
        res_a.optimal_expected_pv,
        res_b.optimal_expected_pv,
        1e-6,
    );
    assert_close(
        "sym_survivor_mo",
        res_a.survivor_monthly_benefit,
        res_b.survivor_monthly_benefit,
        1e-9,
    );
    assert_close(
        "sym_spousal_top_up",
        res_a.spousal_top_up_monthly,
        res_b.spousal_top_up_monthly,
        1e-9,
    );
    assert_eq!(
        res_a.optimal_primary_age,
        res_b.optimal_partner_age.unwrap()
    );
    assert_eq!(
        res_a.optimal_partner_age.unwrap(),
        res_b.optimal_primary_age
    );

    // Young pre-retiree couple (ages 35 & 33) works cleanly without mortality table bounds error
    asym_a.current_age = 35;
    asym_a.partner.as_mut().unwrap().current_age = 33;
    let young = evaluate_social_security_lab(&asym_a, None).expect("young couple");
    assert!(young.selected_expected_pv > 500_000.0);
}

#[test]
fn bridge_funding_modes_benefit_cut_stress_and_after_tax_sensitivity() {
    // 1. Pre-SS bridge cost: single retiring at 60, claiming at 70 (10-year bridge)
    let mut inp = single_input(70);
    inp.target_retirement_age = 60;
    inp.marginal_tax_rate = 0.22;
    inp.state_tax_rate = 0.05;
    inp.state_taxes_social_security = false;
    inp.bridge_funding_mode = BridgeFundingMode::TreasuryLadder;

    let tips_res = evaluate_social_security_lab(&inp, None).unwrap();
    assert_eq!(tips_res.bridge_years, 10);
    let annual_net =
        tips_res.cumulative_series[9].selected - tips_res.cumulative_series[8].selected; // age 70->71
    let expected_tips = annual_net * tips_ladder_pv_factor(10, 0.02).unwrap();
    let expected_port = annual_net * tips_ladder_pv_factor(10, 0.05).unwrap();
    assert_close(
        "bridge_tips",
        tips_res.bridge_cost_treasury_ladder,
        expected_tips,
        1e-6,
    );
    assert_close(
        "bridge_port",
        tips_res.bridge_cost_portfolio,
        expected_port,
        1e-6,
    );
    assert_close(
        "bridge_needed_tips",
        tips_res.bridge_cost_needed,
        expected_tips,
        1e-9,
    );
    assert!(tips_res.bridge_cost_treasury_ladder > tips_res.bridge_cost_portfolio);

    inp.bridge_funding_mode = BridgeFundingMode::Portfolio;
    let port_res = evaluate_social_security_lab(&inp, None).unwrap();
    assert_close(
        "bridge_needed_port",
        port_res.bridge_cost_needed,
        expected_port,
        1e-9,
    );

    // No bridge when retiring at/after claim age
    inp.target_retirement_age = 70;
    let no_bridge = evaluate_social_security_lab(&inp, None).unwrap();
    assert_eq!(no_bridge.bridge_years, 0);
    assert_eq!(no_bridge.bridge_cost_needed, 0.0);

    // 2. State taxes Social Security toggle strictly increases effective tax rate & lowers PV
    let mut state_taxed = single_input(70);
    state_taxed.marginal_tax_rate = 0.22;
    state_taxed.state_tax_rate = 0.06;
    state_taxed.state_taxes_social_security = false;
    let no_state = evaluate_social_security_lab(&state_taxed, None).unwrap();
    state_taxed.state_taxes_social_security = true;
    let with_state = evaluate_social_security_lab(&state_taxed, None).unwrap();
    assert!(with_state.effective_ss_tax_rate > no_state.effective_ss_tax_rate);
    assert!(with_state.selected_expected_pv < no_state.selected_expected_pv);
    assert!(with_state.cumulative_series[33].selected < no_state.cumulative_series[33].selected);

    // 3. Trust-fund benefit cut stress test: 0% -> 15% -> 23%
    let cut0 = evaluate_social_security_lab(&single_input(70), None).unwrap();
    let mut inp15 = single_input(70);
    inp15.benefit_cut_rate = 0.15;
    let cut15 = evaluate_social_security_lab(&inp15, None).unwrap();
    let mut inp23 = single_input(70);
    inp23.benefit_cut_rate = 0.23;
    let cut23 = evaluate_social_security_lab(&inp23, None).unwrap();

    assert_close(
        "cut15_pv",
        cut15.selected_expected_pv,
        cut0.selected_expected_pv * 0.85,
        1e-6,
    );
    assert_close(
        "cut23_pv",
        cut23.selected_expected_pv,
        cut0.selected_expected_pv * 0.77,
        1e-6,
    );
    assert_close(
        "cut23_surv",
        cut23.survivor_monthly_benefit,
        cut0.survivor_monthly_benefit * 0.77,
        1e-9,
    );
    assert!(cut0.selected_expected_pv > cut15.selected_expected_pv);
    assert!(cut15.selected_expected_pv > cut23.selected_expected_pv);

    // Delayed depletion cut starting at age 70 shifts breakeven later and reduces PV gain vs 62
    let mut delayed_cut = single_input(70);
    delayed_cut.benefit_cut_rate = 0.23;
    delayed_cut.benefit_cut_start_age = Some(70);
    let del_res = evaluate_social_security_lab(&delayed_cut, None).unwrap();
    assert!(del_res.breakeven_age_vs_62.unwrap() > cut23.breakeven_age_vs_62.unwrap() + 2.0);
    assert!(del_res.pv_gain_vs_62 < cut23.pv_gain_vs_62);
}

#[test]
fn zero_pia_serde_camel_case_and_input_validation_bounds() {
    // Zero-PIA guard produces clean finite zeros (zero NaNs)
    let mut zero = single_input(67);
    zero.primary_pia_monthly = 0.0;
    let zres = evaluate_social_security_lab(&zero, None).unwrap();
    assert_eq!(zres.selected_expected_pv, 0.0);
    assert_eq!(zres.effective_ss_tax_rate, 0.0);
    assert_eq!(zres.breakeven_age_vs_62, None);
    assert_eq!(zres.bridge_cost_needed, 0.0);

    // Serde camelCase wire round-trip (explicit `null` for Option fields matching TS `number | null`)
    let json = serde_json::to_value(&zres).unwrap();
    assert_eq!(json["isCouple"], false);
    assert_eq!(json["selectedPrimaryAge"], 67);
    assert!(json["selectedPartnerAge"].is_null());
    assert!(json["optimalPartnerAge"].is_null());
    assert!(json["cumulativeSeries"].is_array());
    assert!(json["ageGrid"].is_array());
    let decoded: decision_engine::social_security::SocialSecurityLabResult =
        serde_json::from_value(json).unwrap();
    assert_eq!(decoded, zres);

    // Canonical v2.0 camelCase inputs (`currentAge`, `benefitCutRate`) succeed; legacy `primaryAge` rejected.
    let canonical_input: SocialSecurityLabInput = serde_json::from_str(
        r#"{"currentAge":60,"primaryClaimAge":70,"primaryPiaMonthly":3000,"benefitCutRate":0.15}"#,
    )
    .unwrap();
    assert_eq!(canonical_input.current_age, 60);
    assert_close(
        "canonical_cut",
        canonical_input.benefit_cut_rate,
        0.15,
        1e-12,
    );
    assert!(evaluate_social_security_lab(&canonical_input, None).is_ok());
    assert!(serde_json::from_str::<SocialSecurityLabInput>(
        r#"{"primaryAge":60,"primaryClaimAge":70,"primaryPiaMonthly":3000}"#,
    )
    .is_err());

    // Validation bounds
    let mut bad = single_input(61);
    assert!(evaluate_social_security_lab(&bad, None).is_err());
    bad = single_input(71);
    assert!(evaluate_social_security_lab(&bad, None).is_err());
    bad = single_input(67);
    bad.benefit_cut_rate = 0.75;
    assert!(evaluate_social_security_lab(&bad, None).is_err());
    bad = single_input(67);
    bad.real_rate = f64::NAN;
    assert!(evaluate_social_security_lab(&bad, None).is_err());
    assert!(compare_ss_delay_to_spia(0.0, 0.02, 0.0225, 0.05, None).is_err());
    assert!(build_ss_claiming_table(30_000.0, 0.02, &[61], None).is_err());
    assert!(tips_ladder_pv_factor(0, 0.02).is_err());
}

#[test]
fn couples_split_bridge_and_last_survivor_breakeven_probability() {
    let inp = SocialSecurityLabInput {
        current_age: 60,
        target_retirement_age: 62,
        primary_claim_age: 70,
        primary_pia_monthly: 3_500.0,
        primary_sex: Sex::Male,
        primary_health_multiplier: 0.80,
        partner: Some(PartnerSsInput {
            current_age: 60,
            claim_age: 62,
            pia_monthly: 1_000.0,
            sex: Sex::Female,
            health_multiplier: 0.80,
        }),
        real_rate: 0.02,
        portfolio_real_return: 0.05,
        bridge_funding_mode: BridgeFundingMode::TreasuryLadder,
        marginal_tax_rate: 0.0,
        state_tax_rate: 0.0,
        state_taxes_social_security: false,
        filing_status: Some(FilingStatus::Mfj),
        other_taxable_income: 40_000.0,
        benefit_cut_rate: 0.0,
        benefit_cut_start_age: None,
        tax_config: None,
    };

    let split = evaluate_social_security_lab(&inp, None).unwrap();
    // Bridge spans ages 62..70 (8 yrs), covering ONLY unfilled gap (steady $5,790/mo - partner $700/mo = $5,090/mo)
    assert_eq!(split.bridge_years, 8);
    let expected_gap_annual = 12.0 * (4_340.0 + 1_450.0 - 700.0);
    let expected_tips = expected_gap_annual * tips_ladder_pv_factor(8, 0.02).unwrap();
    assert_close(
        "split_bridge_tips",
        split.bridge_cost_treasury_ladder,
        expected_tips,
        1e-6,
    );
    assert!(split.bridge_cost_treasury_ladder > split.bridge_cost_portfolio);

    // Retiring at 60 adds 2 full-gap years (ages 60..62) on top of the 8 partial-gap years
    let mut early_ret = inp.clone();
    early_ret.target_retirement_age = 60;
    let early = evaluate_social_security_lab(&early_ret, None).unwrap();
    assert_eq!(early.bridge_years, 10);
    assert!(early.bridge_cost_treasury_ladder > split.bridge_cost_treasury_ladder + 100_000.0);

    // Couples break-even survival uses last-survivor probability, strictly exceeding single-life survival!
    let be = split
        .breakeven_age_vs_62
        .expect("split has breakeven vs both-62");
    assert!(be > 75.0 && be < 85.0);
    let p_surv_joint = split.prob_survive_breakeven.expect("joint surv prob");
    let single_male = survival_curve(62, Sex::Male, MortalityBasis::GeneralPop, 0.80).unwrap();
    let lo = (be.floor() as usize) - 62;
    let p_surv_male = single_male.survival[lo];
    assert!(p_surv_joint > p_surv_male + 0.10);
    // Cumulative series crosses claim_62 right around break-even age
    let idx_before = (be.floor() as usize).saturating_sub(62);
    let idx_after = (be.ceil() as usize).saturating_sub(62);
    assert!(
        split.cumulative_series[idx_before].selected
            <= split.cumulative_series[idx_before].claim_62 + 1e-6
    );
    assert!(
        split.cumulative_series[idx_after].selected
            >= split.cumulative_series[idx_after].claim_62 - 1e-6
    );
}

#[cfg(feature = "schema")]
#[test]
fn social_security_types_generate_json_schema_cleanly() {
    let s1 = schemars::schema_for!(SocialSecurityBridgeResult);
    let s2 = schemars::schema_for!(SocialSecurityLabInput);
    let s3 = schemars::schema_for!(decision_engine::social_security::SocialSecurityLabResult);
    assert!(serde_json::to_string(&s1)
        .unwrap()
        .contains("bridge_tips_cost_at_67"));
    assert!(serde_json::to_string(&s2)
        .unwrap()
        .contains("primaryPiaMonthly"));
    assert!(serde_json::to_string(&s3)
        .unwrap()
        .contains("cumulativeSeries"));
}
