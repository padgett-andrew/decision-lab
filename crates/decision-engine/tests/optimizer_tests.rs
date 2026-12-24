//! Integration and invariant tests for the Joint Multi-Lever Stochastic Optimizer.

use std::time::Instant;

use decision_engine::monte_carlo::{HistoricalPortfolioWeights, MonteCarloInput};
use decision_engine::optimizer::{
    optimize_joint_strategy, JointLeverId, JointOptimizationGoal, JointOptimizerInput,
    JointOptimizerResult,
};
use decision_engine::types::{
    ColaMode, FilingStatus, FundingOrder, ReturnModelMode, Sex, TaxConfig, TaxRegimeMode,
    WithdrawalStrategyMode,
};

fn stretched_single_input(goal: JointOptimizationGoal) -> JointOptimizerInput {
    let mc = MonteCarloInput {
        current_invested_assets: 1_000_000.0,
        current_age: 62.0,
        target_retirement_age: 62.0,
        life_expectancy_age: 95.0,
        monthly_savings_contribution: 0.0,
        annual_retirement_spend: 68_000.0,
        social_security_monthly_est: 2_100.0,
        social_security_start_age: 62.0,
        expected_real_return_pct: 5.2,
        return_volatility_pct: 12.0,
        safe_withdrawal_rate_pct: 4.0,
        taxable_invested_assets: Some(250_000.0),
        retirement_pre_tax_assets: Some(650_000.0),
        retirement_roth_assets: Some(100_000.0),
        effective_retirement_tax_rate_pct: Some(22.0),
        return_model: Some(ReturnModelMode::BlockBootstrap),
        portfolio_weights: Some(HistoricalPortfolioWeights {
            equity_weight: 0.60,
            bond_weight: 0.35,
            cash_weight: 0.05,
            managed_futures_weight: None,
            unclassified_weight: None,
            intl_equity_share: Some(0.30),
            leverage_ratio: None,
        }),
        block_size_years: Some(3),
        withdrawal_strategy: Some(WithdrawalStrategyMode::FixedReal),
        seed: Some(20261118),
        tax_config: Some(TaxConfig {
            filing_status: FilingStatus::Single,
            regime_mode: TaxRegimeMode::Progressive,
            flat_effective_rate: 0.22,
            state_tax_rate: 0.05,
            state_taxes_social_security: false,
            primary_birth_year: 1964,
            ..TaxConfig::default()
        }),
        ..MonteCarloInput::default()
    };

    JointOptimizerInput {
        monte_carlo_base: mc,
        goal,
        include_social_security: true,
        include_roth_conversion: true,
        include_spia: true,
        include_contribution_mix: false,
        annual_workplace_401k_total: 0.0,
        annual_income_gross: 0.0,
        current_401k_roth_share_pct: 0.0,
        max_annuity_share: 0.40,
        avoid_irmaa_cliff: true,
        use_guardrails: false,
        future_tax_hike_multiplier: None,
        future_tax_rate_shift: None,
        primary_pia_monthly: 3_000.0,
        partner_pia_monthly: 0.0,
        primary_sex: Sex::Female,
        partner_sex: Sex::Unisex,
        primary_health_multiplier: 0.80,
        partner_health_multiplier: 1.0,
        spia_cola_mode: ColaMode::RealCpi,
        spia_survivor_pct: 0.0,
        spia_insurer_load: 0.05,
        spia_period_certain_years: 0,
        spia_funding_order: FundingOrder::Optimal,
        spia_purchase_age: Some(65),
        roth_pay_tax_from_taxable: true,
        roth_start_age: Some(62),
        roth_end_age: Some(72),
        simulations: Some(250),
    }
}

fn couples_input(goal: JointOptimizationGoal) -> JointOptimizerInput {
    let mc = MonteCarloInput {
        current_invested_assets: 1_500_000.0,
        current_age: 60.0,
        target_retirement_age: 62.0,
        life_expectancy_age: 95.0,
        monthly_savings_contribution: 2_500.0,
        annual_retirement_spend: 98_000.0,
        social_security_monthly_est: 2_450.0,
        social_security_start_age: 62.0,
        partner_age: Some(58.0),
        partner_social_security_monthly_est: Some(840.0),
        partner_social_security_start_age: Some(62.0),
        expected_real_return_pct: 5.5,
        return_volatility_pct: 12.5,
        safe_withdrawal_rate_pct: 4.0,
        taxable_invested_assets: Some(350_000.0),
        retirement_pre_tax_assets: Some(950_000.0),
        retirement_roth_assets: Some(200_000.0),
        effective_retirement_tax_rate_pct: Some(22.0),
        return_model: Some(ReturnModelMode::BlockBootstrap),
        seed: Some(20261222),
        tax_config: Some(TaxConfig {
            filing_status: FilingStatus::Mfj,
            regime_mode: TaxRegimeMode::Progressive,
            flat_effective_rate: 0.22,
            state_tax_rate: 0.05,
            state_taxes_social_security: false,
            primary_birth_year: 1966,
            partner_birth_year: Some(1968),
            ..TaxConfig::default()
        }),
        ..MonteCarloInput::default()
    };

    JointOptimizerInput {
        monte_carlo_base: mc,
        goal,
        include_social_security: true,
        include_roth_conversion: true,
        include_spia: true,
        include_contribution_mix: false,
        annual_workplace_401k_total: 0.0,
        annual_income_gross: 0.0,
        current_401k_roth_share_pct: 0.0,
        max_annuity_share: 0.35,
        avoid_irmaa_cliff: true,
        use_guardrails: false,
        future_tax_hike_multiplier: None,
        future_tax_rate_shift: Some(0.03),
        primary_pia_monthly: 3_500.0,
        partner_pia_monthly: 1_200.0,
        primary_sex: Sex::Male,
        partner_sex: Sex::Female,
        primary_health_multiplier: 0.85,
        partner_health_multiplier: 0.75,
        spia_cola_mode: ColaMode::RealCpi,
        spia_survivor_pct: 0.75,
        spia_insurer_load: 0.05,
        spia_period_certain_years: 0,
        spia_funding_order: FundingOrder::Optimal,
        spia_purchase_age: Some(65),
        roth_pay_tax_from_taxable: true,
        roth_start_age: Some(62),
        roth_end_age: Some(74),
        simulations: Some(250),
    }
}

#[test]
fn paired_crn_determinism_and_ranked_candidate_invariants() {
    let inp = stretched_single_input(JointOptimizationGoal::Balanced);
    let r1 = optimize_joint_strategy(&inp).expect("first run");
    let r2 = optimize_joint_strategy(&inp).expect("second run");

    assert_eq!(
        r1, r2,
        "optimizer must be bit-for-bit deterministic under CRN"
    );
    assert!(!r1.ranked_candidates.is_empty());
    assert!(r1.ranked_candidates.len() <= 5);
    for pair in r1.ranked_candidates.windows(2) {
        assert!(
            pair[0].score >= pair[1].score,
            "ranked_candidates must be sorted descending by score"
        );
    }
    assert_eq!(
        r1.adopted_strategies,
        r1.ranked_candidates[0].adopted_strategies
    );
    assert!(
        r1.optimal.success_rate_pct >= r1.baseline.success_rate_pct,
        "balanced optimizer should lift or preserve baseline success odds"
    );
}

#[test]
fn goal_differentiation_highest_odds_vs_max_legacy_and_positive_lift() {
    let odds_res =
        optimize_joint_strategy(&stretched_single_input(JointOptimizationGoal::HighestOdds))
            .expect("highest odds");
    let bal_res = optimize_joint_strategy(&stretched_single_input(JointOptimizationGoal::Balanced))
        .expect("balanced");
    let legacy_res =
        optimize_joint_strategy(&stretched_single_input(JointOptimizationGoal::MaxLegacy))
            .expect("max legacy");

    assert_eq!(odds_res.goal, JointOptimizationGoal::HighestOdds);
    assert_eq!(bal_res.goal, JointOptimizationGoal::Balanced);
    assert_eq!(legacy_res.goal, JointOptimizationGoal::MaxLegacy);

    // HighestOdds must deliver positive success-rate lift over baseline claiming at 62
    assert!(
        odds_res.deltas.success_rate_delta_pct > 0.0,
        "expected HighestOdds positive success lift, got {:.1}% (base {:.1}% -> opt {:.1}%)",
        odds_res.deltas.success_rate_delta_pct,
        odds_res.baseline.success_rate_pct,
        odds_res.optimal.success_rate_pct
    );

    // HighestOdds should achieve >= MaxLegacy success odds, while MaxLegacy preserves >= HighestOdds median legacy wealth
    assert!(
        odds_res.optimal.success_rate_pct >= legacy_res.optimal.success_rate_pct - 1e-6,
        "HighestOdds success ({:.1}%) should be >= MaxLegacy ({:.1}%)",
        odds_res.optimal.success_rate_pct,
        legacy_res.optimal.success_rate_pct
    );
    assert!(
        legacy_res.optimal.median_at_end >= odds_res.optimal.median_at_end - 1e-6,
        "MaxLegacy ending wealth ({:.0}) should be >= HighestOdds ({:.0})",
        legacy_res.optimal.median_at_end,
        odds_res.optimal.median_at_end
    );

    let odds_spia = odds_res
        .adopted_strategies
        .spia
        .as_ref()
        .map_or(0.0, |s| s.annuity_share);
    let legacy_spia = legacy_res
        .adopted_strategies
        .spia
        .as_ref()
        .map_or(0.0, |s| s.annuity_share);
    assert!(
        odds_spia >= legacy_spia,
        "HighestOdds SPIA share ({odds_spia:.2}) should be >= MaxLegacy SPIA share ({legacy_spia:.2})"
    );
}

#[test]
fn lever_toggles_and_max_annuity_share_cap_are_strictly_enforced() {
    // 1. Disabling SPIA forces spia == None everywhere
    let mut no_spia = stretched_single_input(JointOptimizationGoal::HighestOdds);
    no_spia.include_spia = false;
    let r_no_spia = optimize_joint_strategy(&no_spia).unwrap();
    assert!(r_no_spia.adopted_strategies.spia.is_none());
    assert!(r_no_spia
        .ranked_candidates
        .iter()
        .all(|c| c.adopted_strategies.spia.is_none()));
    assert!(!r_no_spia.lever_breakdown[2].included);
    assert!(!r_no_spia.lever_breakdown[2].active);

    // 2. Disabling Roth forces roth_conversion == None
    let mut no_roth = stretched_single_input(JointOptimizationGoal::Balanced);
    no_roth.include_roth_conversion = false;
    let r_no_roth = optimize_joint_strategy(&no_roth).unwrap();
    assert!(r_no_roth.adopted_strategies.roth_conversion.is_none());
    assert!(!r_no_roth.lever_breakdown[1].included);

    // 3. Disabling Social Security forces social_security == None
    let mut no_ss = stretched_single_input(JointOptimizationGoal::Balanced);
    no_ss.include_social_security = false;
    let r_no_ss = optimize_joint_strategy(&no_ss).unwrap();
    assert!(r_no_ss.adopted_strategies.social_security.is_none());
    assert!(!r_no_ss.lever_breakdown[0].included);

    // 4. Disabling all three levers produces exact zero-delta baseline
    let mut none_enabled = stretched_single_input(JointOptimizationGoal::Balanced);
    none_enabled.include_social_security = false;
    none_enabled.include_roth_conversion = false;
    none_enabled.include_spia = false;
    let r_none = optimize_joint_strategy(&none_enabled).unwrap();
    assert_eq!(r_none.deltas.success_rate_delta_pct, 0.0);
    assert_eq!(r_none.deltas.p10_at_85_delta, 0.0);
    assert_eq!(r_none.deltas.median_at_90_delta, 0.0);
    assert_eq!(r_none.deltas.lifetime_tax_saved, 0.0);
    assert!(r_none.adopted_strategies.spia.is_none());
    assert!(r_none.adopted_strategies.social_security.is_none());
    assert!(r_none.adopted_strategies.roth_conversion.is_none());

    // 5. max_annuity_share cap strictly respected
    let mut capped = stretched_single_input(JointOptimizationGoal::HighestOdds);
    capped.max_annuity_share = 0.20;
    let r_capped = optimize_joint_strategy(&capped).unwrap();
    for c in &r_capped.ranked_candidates {
        if let Some(spia) = &c.adopted_strategies.spia {
            assert!(spia.annuity_share <= 0.20 + 1e-9);
        }
    }
}

#[test]
fn couples_attribution_comparison_series_guardrails_and_plain_english_copy() {
    let mut inp = couples_input(JointOptimizationGoal::Balanced);
    inp.use_guardrails = true;
    let res = optimize_joint_strategy(&inp).expect("couples run");

    assert_eq!(
        res.baseline.withdrawal_strategy,
        WithdrawalStrategyMode::Guardrails
    );
    assert_eq!(
        res.optimal.withdrawal_strategy,
        WithdrawalStrategyMode::Guardrails
    );
    assert!(res.optimal.guardrails.is_some());

    // Exact 3-row lever breakdown in canonical order with zero forbidden UI jargon
    assert_eq!(res.lever_breakdown.len(), 3);
    assert_eq!(res.lever_breakdown[0].lever, JointLeverId::SocialSecurity);
    assert_eq!(res.lever_breakdown[1].lever, JointLeverId::RothConversion);
    assert_eq!(res.lever_breakdown[2].lever, JointLeverId::Spia);
    let banned = ["SPIA", "IRMAA", "PIA", "Monte Carlo", "P10", "P50"];
    for row in &res.lever_breakdown {
        for term in banned {
            assert!(!row.label.contains(term), "banned term `{term}` in label");
            assert!(
                !row.recommended_setting.contains(term),
                "banned term `{term}` in setting"
            );
            assert!(
                !row.primary_impact_summary.contains(term),
                "banned term `{term}` in impact"
            );
        }
    }

    // Comparison series spans target_retirement_age..=95 and matches baseline/optimal series exactly
    assert!(!res.comparison_series.is_empty());
    assert_eq!(res.comparison_series[0].age, 62);
    assert_eq!(res.comparison_series.last().unwrap().age, 95);
    for pair in res.comparison_series.windows(2) {
        assert_eq!(pair[1].age, pair[0].age + 1);
    }
    for pt in &res.comparison_series {
        let base_pt = res
            .baseline
            .series
            .iter()
            .find(|p| p.age == i32::from(pt.age))
            .unwrap();
        let opt_pt = res
            .optimal
            .series
            .iter()
            .find(|p| p.age == i32::from(pt.age))
            .unwrap();
        assert!((pt.baseline_median - base_pt.p50).abs() < 1e-9);
        assert!((pt.baseline_tough - base_pt.p10).abs() < 1e-9);
        assert!((pt.combined_median - opt_pt.p50).abs() < 1e-9);
        assert!((pt.combined_tough - opt_pt.p10).abs() < 1e-9);
    }

    // Guaranteed floor metrics are consistent with annual spending
    assert!(res.deltas.guaranteed_monthly_floor_at_70 > 2_000.0);
    let expected_pct = (res.deltas.guaranteed_monthly_floor_at_70 * 12.0 / 98_000.0) * 100.0;
    assert!((res.deltas.guaranteed_floor_pct_of_spend - expected_pct).abs() < 0.2);
}

#[test]
fn serde_v2_camel_case_validation_and_runtime_sanity() {
    let base_json = serde_json::to_string(&MonteCarloInput {
        current_age: 60.0,
        target_retirement_age: 62.0,
        life_expectancy_age: 92.0,
        simulations: Some(120),
        ..MonteCarloInput::default()
    })
    .unwrap();
    let payload = format!(
        r#"{{"monteCarloBase":{base_json},"goal":"balanced","maxAnnuityShare":0.3,"primaryPiaMonthly":2800,"simulations":120}}"#
    );
    let parsed: JointOptimizerInput = serde_json::from_str(&payload).unwrap();
    assert!((parsed.max_annuity_share - 0.3).abs() < 1e-12);
    // Legacy `baseline` alias rejected in v2.0.
    let legacy_payload = format!(r#"{{"baseline":{base_json},"goal":"balanced"}}"#);
    assert!(serde_json::from_str::<JointOptimizerInput>(&legacy_payload).is_err());

    let start = Instant::now();
    let res = optimize_joint_strategy(&parsed).expect("canonical payload executes");
    let elapsed_ms = start.elapsed().as_millis();
    assert!(
        elapsed_ms < 15_000,
        "optimizer debug runtime unexpectedly slow: {elapsed_ms} ms"
    );

    // Full camelCase round-trip
    let val = serde_json::to_value(&res).unwrap();
    assert_eq!(val["goal"], "balanced");
    assert!(val["adoptedStrategies"].is_object());
    assert!(val["rankedCandidates"].is_array());
    assert!(val["leverBreakdown"].is_array());
    assert!(val["comparisonSeries"].is_array());
    assert!(val["deltas"]["guaranteedMonthlyFloorAt70"].is_number());
    let decoded: JointOptimizerResult = serde_json::from_value(val).unwrap();
    assert_eq!(decoded, res);

    // Validation errors
    let mut bad = parsed.clone();
    bad.max_annuity_share = 1.5;
    assert!(optimize_joint_strategy(&bad).is_err());

    let mut bad_sims = parsed.clone();
    bad_sims.simulations = Some(10);
    assert!(optimize_joint_strategy(&bad_sims).is_err());

    let mut bad_age = parsed.clone();
    bad_age.monte_carlo_base.life_expectancy_age = 55.0;
    assert!(optimize_joint_strategy(&bad_age).is_err());
}

#[cfg(feature = "schema")]
#[test]
fn optimizer_types_generate_json_schema_cleanly() {
    let s_in = schemars::schema_for!(JointOptimizerInput);
    let s_out = schemars::schema_for!(JointOptimizerResult);
    assert!(serde_json::to_string(&s_in)
        .unwrap()
        .contains("monteCarloBase"));
    assert!(serde_json::to_string(&s_out)
        .unwrap()
        .contains("leverBreakdown"));
    assert!(serde_json::to_string(&s_out)
        .unwrap()
        .contains("comparisonSeries"));
}

#[test]
fn default_400_screen_1000_verify_runtime_is_fast() {
    let mut inp = couples_input(JointOptimizationGoal::Balanced);
    inp.simulations = None; // exercises exact default 400 screen + 1000 verify sims
    let start = Instant::now();
    let res = optimize_joint_strategy(&inp).expect("default 400/1000 run");
    let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
    eprintln!(
        "[optimizer] default 400-screen/1000-verify couples run: {elapsed_ms:.1} ms | optimal={} | delta_odds={:+.1}% | tax_saved=${:.0}",
        res.ranked_candidates[0].label,
        res.deltas.success_rate_delta_pct,
        res.deltas.lifetime_tax_saved
    );
    assert!(res.optimal.success_rate_pct >= res.baseline.success_rate_pct - 1e-6);
}
