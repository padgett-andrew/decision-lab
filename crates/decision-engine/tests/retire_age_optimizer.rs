//! Unit and property tests for:
//! - Full-lifecycle "When Could We Retire?" solver (`solve_retirement_age`)
//! - `retire_3_yrs_later` / `retire_3_yrs_earlier` SPIA & Roth anchor shifting
//! - Dynamic pre-retirement taxable cost-basis tracking
//! - Multi-objective 5-goal Joint Optimizer (`HighestOdds`, `Balanced`, `TaxEfficiency`,
//!   `EarlyRetirement`, `MaxLegacy`), decoupled SPIA purchase ages, `ContributionMix`
//!   after-tax contribution parity, and close-call honesty
//! - Progressive federal + state `TaxConfig` integration in SPIA and Social Security labs.

use decision_engine::monte_carlo::{
    run_monte_carlo_retirement, solve_retirement_age, HistoricalPortfolioWeights, MonteCarloInput,
    RetirementAgeSolverInput,
};
use decision_engine::optimizer::{
    optimize_joint_strategy, JointLeverId, JointOptimizationGoal, JointOptimizerInput,
};
use decision_engine::social_security::{
    evaluate_social_security_lab, BridgeFundingMode, PartnerSsInput, SocialSecurityLabInput,
};
use decision_engine::spia::{
    evaluate_spia_couples, CouplesSpiaInput, PartnerSpiaInput, SpiaParams,
};
use decision_engine::tax::StateCode;
use decision_engine::types::{
    AdoptedRothConversionStrategy, AdoptedSocialSecurityStrategy, AdoptedSpiaStrategy,
    AdoptedStrategies, ColaMode, FilingStatus, FundingOrder, ReturnModelMode, Sex,
    SurvivorReductionRule, TaxConfig, TaxRegimeMode, WithdrawalStrategyMode,
};

fn couple_mc_base() -> MonteCarloInput {
    MonteCarloInput {
        current_invested_assets: 450_000.0,
        current_age: 34.0,
        target_retirement_age: 56.0,
        life_expectancy_age: 92.0,
        monthly_savings_contribution: 4_500.0,
        annual_retirement_spend: 92_000.0,
        social_security_monthly_est: 2_600.0,
        social_security_start_age: 67.0,
        partner_age: Some(32.0),
        partner_social_security_monthly_est: Some(1_600.0),
        partner_social_security_start_age: Some(67.0),
        expected_real_return_pct: 5.5,
        return_volatility_pct: 12.0,
        safe_withdrawal_rate_pct: 4.0,
        taxable_invested_assets: Some(150_000.0),
        retirement_pre_tax_assets: Some(220_000.0),
        retirement_roth_assets: Some(80_000.0),
        annual_pre_tax_contribution: Some(30_000.0),
        annual_roth_contribution: Some(12_000.0),
        annual_taxable_contribution: Some(12_000.0),
        annual_income_gross: Some(220_000.0),
        return_model: Some(ReturnModelMode::BlockBootstrap),
        portfolio_weights: Some(HistoricalPortfolioWeights {
            equity_weight: 0.75,
            bond_weight: 0.25,
            cash_weight: 0.0,
            intl_equity_share: Some(0.30),
            ..Default::default()
        }),
        block_size_years: Some(3),
        withdrawal_strategy: Some(WithdrawalStrategyMode::FixedReal),
        seed: Some(20_261_222),
        current_year: Some(2026),
        tax_config: Some(TaxConfig {
            filing_status: FilingStatus::Mfj,
            regime_mode: TaxRegimeMode::Progressive,
            state_code: Some(StateCode::MN),
            primary_birth_year: 1992,
            partner_birth_year: Some(1994),
            ..TaxConfig::default()
        }),
        ..MonteCarloInput::default()
    }
}

fn default_optimizer_input(
    mc: MonteCarloInput,
    goal: JointOptimizationGoal,
) -> JointOptimizerInput {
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
        primary_pia_monthly: 2_800.0,
        partner_pia_monthly: 1_700.0,
        primary_sex: Sex::Male,
        partner_sex: Sex::Female,
        primary_health_multiplier: 0.85,
        partner_health_multiplier: 0.80,
        spia_cola_mode: ColaMode::RealCpi,
        spia_survivor_pct: 0.75,
        spia_insurer_load: 0.05,
        spia_period_certain_years: 0,
        spia_funding_order: FundingOrder::Optimal,
        spia_purchase_age: None,
        roth_pay_tax_from_taxable: true,
        roth_start_age: None,
        roth_end_age: None,
        simulations: Some(150),
    }
}

#[test]
fn solve_retirement_age_monotonicity_thresholds_bridge_and_optimal_comparison() {
    let base = couple_mc_base();
    let opt_strat = AdoptedStrategies {
        social_security: Some(AdoptedSocialSecurityStrategy {
            enabled: true,
            primary_claim_age: 70,
            partner_claim_age: Some(67),
            primary_pia_monthly: 2_600.0,
            partner_pia_monthly: 1_600.0,
        }),
        roth_conversion: Some(AdoptedRothConversionStrategy {
            enabled: true,
            target_bracket_rate_pct: 22.0,
            start_age: 56,
            end_age: 74,
            pay_tax_from_taxable: true,
            avoid_irmaa_cliff: true,
        }),
        spia: None,
        contribution_mix: None,
    };

    let req = RetirementAgeSolverInput {
        monte_carlo_base: base,
        min_age: Some(46),
        max_age: Some(66),
        simulations: Some(150),
        include_optimal_comparison: true,
        optimal_strategies: Some(opt_strat),
        compute_levers: true,
    };

    let res = solve_retirement_age(&req).expect("solver succeeds");
    let res2 = solve_retirement_age(&req).expect("solver deterministic");
    assert_eq!(res, res2, "paired CRN solver must be deterministic");

    assert_eq!(res.curve.len(), 21);
    assert_eq!(res.curve.first().unwrap().retirement_age, 46);
    assert_eq!(res.curve.last().unwrap().retirement_age, 66);
    assert_eq!(res.curve[0].calendar_year, 2026 + (46 - 34));

    // Paired CRN monotonicity: success rate and median retirement wealth rise with later retirement.
    for pair in res.curve.windows(2) {
        assert_eq!(pair[1].retirement_age, pair[0].retirement_age + 1);
        assert_eq!(pair[1].calendar_year, pair[0].calendar_year + 1);
        assert!(
            pair[1].success_rate_pct + 1.0 >= pair[0].success_rate_pct,
            "success curve dipped unexpectedly from age {} ({:.1}%) to age {} ({:.1}%)",
            pair[0].retirement_age,
            pair[0].success_rate_pct,
            pair[1].retirement_age,
            pair[1].success_rate_pct
        );
        assert!(
            pair[1].median_at_retirement > pair[0].median_at_retirement,
            "median balance at retirement should increase strictly from age {} to {}",
            pair[0].retirement_age,
            pair[1].retirement_age
        );
    }
    assert!(
        res.curve.last().unwrap().success_rate_pct > res.curve.first().unwrap().success_rate_pct
    );

    // Threshold ordering: earliest_85 <= earliest_90 <= earliest_95.
    let a85 = res.earliest_age_85_pct.expect("reaches 85%");
    let a90 = res.earliest_age_90_pct.expect("reaches 90%");
    let a95 = res.earliest_age_95_pct.expect("reaches 95%");
    assert!(a85 <= a90 && a90 <= a95, "expected {a85} <= {a90} <= {a95}");

    // Pre-59.5 bridge invariants.
    for pt in &res.curve {
        if pt.retirement_age <= 59 {
            let expected_req = ((59.5 - f64::from(pt.retirement_age)) * 10.0).round() / 10.0;
            assert!((pt.pre59_bridge_years_required - expected_req).abs() < 1e-6);
            assert!(pt.pre59_bridge_years_funded >= 0.0);
            assert!(pt.pre59_bridge_years_funded <= pt.pre59_bridge_years_required + 1e-9);
        } else {
            assert_eq!(pt.pre59_bridge_years_required, 0.0);
            assert_eq!(pt.pre59_bridge_years_funded, 0.0);
        }
    }

    // Optimal comparison curve populated and matches length.
    let opt_curve = res.optimal_curve.as_ref().expect("optimal curve populated");
    assert_eq!(opt_curve.len(), res.curve.len());
    assert!(res.optimal_earliest_age_90_pct.is_some());
    assert!(res.strategy_years_earlier.is_some());

    // Actionable levers all produce positive fractional years earlier.
    assert!(
        res.levers.extra_savings_500_mo_years_earlier > 0.0,
        "extra $500/mo should pull retirement earlier, got {}",
        res.levers.extra_savings_500_mo_years_earlier
    );
    assert!(
        res.levers.lower_spend_10k_yr_years_earlier > 0.0,
        "lowering spend by $10k/yr should pull retirement earlier, got {}",
        res.levers.lower_spend_10k_yr_years_earlier
    );
    assert!(
        res.levers.guardrails_years_earlier > 0.0,
        "guardrails should pull retirement earlier for FixedReal base, got {}",
        res.levers.guardrails_years_earlier
    );

    // When base already uses Guardrails, guardrails lever is exactly 0.0.
    let mut gr_req = req.clone();
    gr_req.monte_carlo_base.withdrawal_strategy = Some(WithdrawalStrategyMode::Guardrails);
    gr_req.include_optimal_comparison = false;
    let gr_res = solve_retirement_age(&gr_req).expect("guardrails base succeeds");
    assert_eq!(gr_res.levers.guardrails_years_earlier, 0.0);

    // Validation errors.
    let mut bad = req.clone();
    bad.min_age = Some(65);
    bad.max_age = Some(60);
    assert!(solve_retirement_age(&bad).is_err());

    // Serde camelCase round-trip.
    let val = serde_json::to_value(&res).expect("serialize");
    assert!(val["earliestAge90Pct"].is_number());
    assert!(val["levers"]["extraSavings500MoYearsEarlier"].is_number());
    let decoded: decision_engine::RetirementAgeSolverResult =
        serde_json::from_value(val).expect("deserialize");
    assert_eq!(decoded, res);
}

#[test]
fn retire_3_yrs_later_shifts_anchored_spia_and_roth_preventing_working_age_purchase() {
    let mut mc = couple_mc_base();
    mc.current_age = 30.0;
    mc.partner_age = Some(29.0);
    mc.target_retirement_age = 55.0;
    mc.simulations = Some(150);
    mc.skip_sensitivity = false;
    mc.adopted_strategies = Some(AdoptedStrategies {
        spia: Some(AdoptedSpiaStrategy {
            enabled: true,
            purchase_age: 55,
            annuity_share: 0.30,
            survivor_pct: 0.75,
            cola_mode: ColaMode::RealCpi,
            period_certain_years: 0,
            insurer_load: 0.05,
            funding_order: FundingOrder::Optimal,
            primary_sex: Some(Sex::Male),
            partner_sex: Some(Sex::Female),
            primary_health_multiplier: Some(0.85),
            partner_health_multiplier: Some(0.80),
        }),
        social_security: None,
        roth_conversion: Some(AdoptedRothConversionStrategy {
            enabled: true,
            target_bracket_rate_pct: 22.0,
            start_age: 55,
            end_age: 72,
            pay_tax_from_taxable: true,
            avoid_irmaa_cliff: true,
        }),
        contribution_mix: None,
    });

    let res = run_monte_carlo_retirement(&mc);
    let sens = res.sensitivity.expect("sensitivity populated");

    // Retiring 3 years later (age 58) must NOT trigger the age-55 SPIA while still working!
    assert!(
        sens.retire_3_yrs_later.median_at_retirement > sens.baseline.median_at_retirement * 1.10,
        "retire_3_yrs_later median at retirement (${:.0}) should substantially exceed baseline (${:.0}) without premature SPIA drain",
        sens.retire_3_yrs_later.median_at_retirement,
        sens.baseline.median_at_retirement
    );
    assert!(
        sens.retire_3_yrs_later.success_rate_pct >= sens.baseline.success_rate_pct,
        "retire_3_yrs_later odds ({:.1}%) must be >= baseline ({:.1}%)",
        sens.retire_3_yrs_later.success_rate_pct,
        sens.baseline.success_rate_pct
    );
    assert!(
        sens.retire_3_yrs_earlier.median_at_retirement < sens.baseline.median_at_retirement,
        "retire_3_yrs_earlier median at retirement should be lower than baseline"
    );
}

#[test]
fn dynamic_taxable_cost_basis_accumulation_captures_long_horizon_unrealized_gains() {
    // All-taxable saver starting at age 30 with 0% initial unrealized gains compounding 25 years.
    let long_horizon = MonteCarloInput {
        current_invested_assets: 350_000.0,
        taxable_invested_assets: Some(350_000.0),
        retirement_pre_tax_assets: Some(0.0),
        retirement_roth_assets: Some(0.0),
        current_age: 30.0,
        target_retirement_age: 55.0,
        life_expectancy_age: 88.0,
        monthly_savings_contribution: 2_000.0,
        annual_taxable_contribution: Some(24_000.0),
        annual_pre_tax_contribution: Some(0.0),
        annual_roth_contribution: Some(0.0),
        annual_retirement_spend: 120_000.0,
        social_security_monthly_est: 0.0,
        social_security_start_age: 67.0,
        expected_real_return_pct: 6.5,
        return_volatility_pct: 10.0,
        safe_withdrawal_rate_pct: 4.0,
        return_model: Some(ReturnModelMode::Parametric),
        simulations: Some(150),
        seed: Some(99),
        skip_sensitivity: true,
        tax_config: Some(TaxConfig {
            filing_status: FilingStatus::Single,
            regime_mode: TaxRegimeMode::Progressive,
            embedded_gain_share: 0.0, // freshly bought today -> 100% basis at age 30
            state_tax_rate: 0.0,
            include_irmaa: false,
            include_rmd: false,
            ..TaxConfig::default()
        }),
        ..MonteCarloInput::default()
    };

    let res_long = run_monte_carlo_retirement(&long_horizon);
    let tax_long = res_long.tax_summary.expect("tax summary");

    // Already-retired at age 55 with 0% embedded gains -> zero LTCG federal tax.
    let mut immediate = long_horizon.clone();
    immediate.current_age = 55.0;
    immediate.current_invested_assets = res_long.median_at_retirement;
    immediate.taxable_invested_assets = Some(res_long.median_at_retirement);
    immediate.monthly_savings_contribution = 0.0;
    immediate.annual_taxable_contribution = Some(0.0);
    let res_imm = run_monte_carlo_retirement(&immediate);
    let tax_imm = res_imm.tax_summary.expect("immediate tax summary");

    assert!(
        tax_long.median_lifetime_federal_tax > 50_000.0,
        "25 years of taxable compounding should generate substantial unrealized gains & LTCG tax, got ${:.0}",
        tax_long.median_lifetime_federal_tax
    );
    assert!(
        tax_long.median_lifetime_federal_tax > tax_imm.median_lifetime_federal_tax + 50_000.0,
        "accumulated gain share must drive far more LTCG tax (${:.0}) than 0-basis immediate retirement (${:.0})",
        tax_long.median_lifetime_federal_tax,
        tax_imm.median_lifetime_federal_tax
    );
}

#[test]
fn optimizer_all_five_goals_and_early_retirement_minimizes_90_pct_age() {
    let mut mc = couple_mc_base();
    mc.current_age = 52.0;
    mc.partner_age = Some(50.0);
    mc.target_retirement_age = 58.0;
    mc.current_invested_assets = 1_250_000.0;
    mc.taxable_invested_assets = Some(300_000.0);
    mc.retirement_pre_tax_assets = Some(800_000.0);
    mc.retirement_roth_assets = Some(150_000.0);
    mc.social_security_monthly_est = 1_960.0; // claiming 62 on $2,800 PIA
    mc.social_security_start_age = 62.0;
    mc.partner_social_security_monthly_est = Some(1_190.0); // claiming 62 on $1,700 PIA
    mc.partner_social_security_start_age = Some(62.0);
    mc.annual_retirement_spend = 96_000.0;

    let goals = [
        JointOptimizationGoal::HighestOdds,
        JointOptimizationGoal::Balanced,
        JointOptimizationGoal::TaxEfficiency,
        JointOptimizationGoal::EarlyRetirement,
        JointOptimizationGoal::MaxLegacy,
    ];
    let mut results = Vec::new();
    for g in goals {
        let inp = default_optimizer_input(mc.clone(), g);
        let res = optimize_joint_strategy(&inp).expect("goal succeeds");
        assert_eq!(res.goal, g);
        assert!(!res.ranked_candidates.is_empty());
        assert!(res.runner_up_gap_pct >= 0.0 && res.runner_up_gap_pct.is_finite());
        assert_eq!(
            res.is_close_call,
            res.ranked_candidates.len() >= 2 && res.runner_up_gap_pct < 1.5
        );
        results.push(res);
    }

    let highest_odds = &results[0];
    let tax_eff = &results[2];
    let early_ret = &results[3];
    let max_legacy = &results[4];

    assert!(
        highest_odds.optimal.success_rate_pct >= max_legacy.optimal.success_rate_pct - 1e-6,
        "HighestOdds ({:.1}%) should be >= MaxLegacy ({:.1}%)",
        highest_odds.optimal.success_rate_pct,
        max_legacy.optimal.success_rate_pct
    );
    assert!(
        max_legacy.optimal.median_at_end >= highest_odds.optimal.median_at_end - 1e-6,
        "MaxLegacy ending wealth (${:.0}) should be >= HighestOdds (${:.0})",
        max_legacy.optimal.median_at_end,
        highest_odds.optimal.median_at_end
    );
    assert!(
        tax_eff.deltas.lifetime_tax_saved >= highest_odds.deltas.lifetime_tax_saved - 1_000.0,
        "TaxEfficiency tax saved (${:.0}) should match or beat HighestOdds (${:.0})",
        tax_eff.deltas.lifetime_tax_saved,
        highest_odds.deltas.lifetime_tax_saved
    );

    if let (Some(base_age), Some(opt_age)) = (
        early_ret.earliest_retirement_age_baseline,
        early_ret.earliest_retirement_age_optimal,
    ) {
        assert!(
            opt_age <= base_age,
            "EarlyRetirement optimal 90% age ({opt_age}) should be <= baseline ({base_age})"
        );
    }
}

#[test]
fn optimizer_decouples_spia_purchase_age_from_early_retirement_and_avoids_wealth_destroying_spia() {
    // Young, high-savings early retiree targeting age 55 with strong baseline odds.
    let mut mc = couple_mc_base();
    mc.current_age = 28.0;
    mc.partner_age = Some(27.0);
    mc.target_retirement_age = 55.0;
    mc.current_invested_assets = 280_000.0;
    mc.taxable_invested_assets = Some(90_000.0);
    mc.retirement_pre_tax_assets = Some(130_000.0);
    mc.retirement_roth_assets = Some(60_000.0);
    mc.monthly_savings_contribution = 5_500.0;
    mc.annual_pre_tax_contribution = Some(36_000.0);
    mc.annual_roth_contribution = Some(14_000.0);
    mc.annual_taxable_contribution = Some(16_000.0);
    mc.annual_retirement_spend = 95_000.0;

    let inp = default_optimizer_input(mc, JointOptimizationGoal::Balanced);
    let res = optimize_joint_strategy(&inp).expect("early retiree balanced optimization");

    // No candidate with a SPIA should ever buy at age 55 when spia_purchase_age is None.
    for cand in &res.ranked_candidates {
        if let Some(spia) = &cand.adopted_strategies.spia {
            assert!(
                spia.purchase_age >= 62,
                "early retiree SPIA purchase_age must be decoupled (>= 62), got {}",
                spia.purchase_age
            );
        }
    }

    // Balanced certainty-equivalent hurdle prevents picking a wealth-destroying SPIA on high-odds early retirees.
    if res.baseline.success_rate_pct >= 90.0 {
        assert!(
            res.deltas.p50_end_delta > -0.15 * res.baseline.median_at_end,
            "Balanced goal should not destroy >15% median wealth on an already-safe plan (delta ${:.0} vs base ${:.0})",
            res.deltas.p50_end_delta,
            res.baseline.median_at_end
        );
    }
}

#[test]
fn optimizer_contribution_mix_lever_honest_after_tax_parity_and_four_row_attribution() {
    // Scenario A: High working income ($300k, 24%+ federal + MN progressive state) vs moderate
    // retirement spending ($82k). With economically honest after-tax parity, shifting Pre-Tax
    // -> Roth deducts working-age tax from taxable savings, so Pre-Tax remains competitive/superior.
    let mut high_earner_mc = couple_mc_base();
    high_earner_mc.current_age = 35.0;
    high_earner_mc.partner_age = Some(34.0);
    high_earner_mc.target_retirement_age = 57.0;
    high_earner_mc.annual_income_gross = Some(300_000.0);
    high_earner_mc.monthly_savings_contribution = 7_500.0;
    high_earner_mc.annual_pre_tax_contribution = Some(46_000.0);
    high_earner_mc.annual_roth_contribution = Some(14_000.0);
    high_earner_mc.annual_taxable_contribution = Some(30_000.0);
    high_earner_mc.annual_retirement_spend = 82_000.0;

    let mut inp = default_optimizer_input(high_earner_mc, JointOptimizationGoal::Balanced);
    inp.include_contribution_mix = true;
    inp.annual_workplace_401k_total = 46_000.0;
    inp.annual_income_gross = 300_000.0;
    inp.current_401k_roth_share_pct = 0.0;
    inp.include_spia = false;

    let res = optimize_joint_strategy(&inp).expect("contribution mix optimization succeeds");
    assert_eq!(res.lever_breakdown.len(), 4);
    assert_eq!(res.lever_breakdown[3].lever, JointLeverId::ContributionMix);
    assert!(res.lever_breakdown[3].included);
    let banned = ["SPIA", "IRMAA", "PIA", "Monte Carlo", "P10", "P50"];
    for term in banned {
        assert!(!res.lever_breakdown[3].label.contains(term));
        assert!(!res.lever_breakdown[3].recommended_setting.contains(term));
        assert!(!res.lever_breakdown[3].primary_impact_summary.contains(term));
    }

    // With high working marginal tax rate (~32% fed+MN) and low retirement bracket (~12%),
    // honest after-tax parity must NOT blindly jump to 100% Roth 401(k).
    let chosen_roth_share = res
        .adopted_strategies
        .contribution_mix
        .as_ref()
        .map_or(0.0, |c| c.roth_401k_share_pct);
    assert!(
        chosen_roth_share < 100.0,
        "high-bracket worker with low retirement spend should not jump to 100% Roth under after-tax parity, got {chosen_roth_share}%"
    );

    // Same high-bracket worker under TaxEfficiency must ALSO account for working-year taxes
    // paid when shifting to Roth (never treating retirement-only tax reduction as a free lunch).
    let mut tax_eff_inp = inp.clone();
    tax_eff_inp.goal = JointOptimizationGoal::TaxEfficiency;
    let tax_eff_res =
        optimize_joint_strategy(&tax_eff_inp).expect("tax-efficiency contribution mix succeeds");
    let tax_eff_roth_share = tax_eff_res
        .adopted_strategies
        .contribution_mix
        .as_ref()
        .map_or(0.0, |c| c.roth_401k_share_pct);
    assert!(
        tax_eff_roth_share < 100.0,
        "TaxEfficiency must include working-year taxes and not jump to 100% Roth for a high-bracket worker, got {tax_eff_roth_share}%"
    );

    // Scenario B: Zero taxable contribution overflow (base_taxable == 0) scales Roth dollars cleanly
    // and never inflates total contributions or fails when low-bracket worker faces tax hike.
    let mut zero_tx_mc = couple_mc_base();
    zero_tx_mc.current_age = 38.0;
    zero_tx_mc.partner_age = Some(37.0);
    zero_tx_mc.target_retirement_age = 60.0;
    zero_tx_mc.annual_income_gross = Some(95_000.0);
    zero_tx_mc.monthly_savings_contribution = 2_000.0;
    zero_tx_mc.annual_pre_tax_contribution = Some(24_000.0);
    zero_tx_mc.annual_roth_contribution = Some(0.0);
    zero_tx_mc.annual_taxable_contribution = Some(0.0);
    zero_tx_mc.annual_retirement_spend = 72_000.0;
    zero_tx_mc.tax_config = Some(TaxConfig {
        filing_status: FilingStatus::Mfj,
        regime_mode: TaxRegimeMode::Progressive,
        state_code: Some(StateCode::TX),
        ..TaxConfig::default()
    });

    let mut low_inp = default_optimizer_input(zero_tx_mc, JointOptimizationGoal::TaxEfficiency);
    low_inp.include_contribution_mix = true;
    low_inp.annual_workplace_401k_total = 24_000.0;
    low_inp.annual_income_gross = 95_000.0;
    low_inp.current_401k_roth_share_pct = 0.0;
    low_inp.future_tax_rate_shift = Some(0.08);
    low_inp.include_spia = false;

    let low_res =
        optimize_joint_strategy(&low_inp).expect("zero-taxable contribution mix succeeds");
    assert_eq!(low_res.lever_breakdown.len(), 4);
    assert!(low_res.optimal.median_at_end.is_finite());
}

#[test]
fn optimizer_close_call_flag_and_all_levers_disabled_baseline() {
    let mc = couple_mc_base();
    let mut none_enabled = default_optimizer_input(mc, JointOptimizationGoal::Balanced);
    none_enabled.include_social_security = false;
    none_enabled.include_roth_conversion = false;
    none_enabled.include_spia = false;
    none_enabled.include_contribution_mix = false;

    let res = optimize_joint_strategy(&none_enabled).expect("baseline-only succeeds");
    assert_eq!(res.ranked_candidates.len(), 1);
    assert!(!res.is_close_call);
    assert_eq!(res.runner_up_gap_pct, 0.0);
    assert_eq!(
        res.earliest_retirement_age_baseline,
        res.earliest_retirement_age_optimal
    );
}

#[test]
fn spia_and_ss_labs_progressive_tax_config_reflects_federal_and_state_rules() {
    // 1. Couples SPIA Lab: TX ($0 state) vs MN (progressive state) vs None (legacy flat).
    let base_primary = SpiaParams {
        purchase_age: 65,
        sex: Sex::Male,
        traditional_balance: 800_000.0,
        taxable_balance: 300_000.0,
        roth_balance: 100_000.0,
        target_annual_spending: 115_000.0,
        ss_annual_real: 32_000.0,
        ss_start_age: 67,
        marginal_tax_rate: 0.15,
        ..SpiaParams::default()
    };
    let partner = PartnerSpiaInput {
        age: 64,
        sex: Sex::Female,
        health_multiplier: 0.85,
        ss_annual_real: 20_000.0,
        ss_start_age: 67,
        survivor_pct: 0.75,
        reduction_rule: SurvivorReductionRule::EitherDeath,
    };

    let tx_cfg = TaxConfig {
        filing_status: FilingStatus::Mfj,
        regime_mode: TaxRegimeMode::Progressive,
        state_code: Some(StateCode::TX),
        ..TaxConfig::default()
    };
    let mn_cfg = TaxConfig {
        filing_status: FilingStatus::Mfj,
        regime_mode: TaxRegimeMode::Progressive,
        state_code: Some(StateCode::MN),
        ..TaxConfig::default()
    };

    let rate_tx = SpiaParams {
        tax_config: Some(tx_cfg.clone()),
        ..base_primary.clone()
    }
    .resolved_marginal_tax_rate(Some(partner.age), partner.ss_annual_real);
    let rate_mn = SpiaParams {
        tax_config: Some(mn_cfg.clone()),
        ..base_primary.clone()
    }
    .resolved_marginal_tax_rate(Some(partner.age), partner.ss_annual_real);
    assert!(
        rate_mn > rate_tx + 0.04,
        "MN progressive marginal rate ({rate_mn:.4}) should exceed TX ({rate_tx:.4}) by >4%"
    );

    let spia_tx = evaluate_spia_couples(
        &CouplesSpiaInput {
            primary: SpiaParams {
                tax_config: Some(tx_cfg.clone()),
                ..base_primary.clone()
            },
            partner: Some(partner.clone()),
            funding_order: FundingOrder::Optimal,
            override_annuity_share: Some(0.25),
        },
        None,
    )
    .expect("SPIA TX");
    let spia_mn = evaluate_spia_couples(
        &CouplesSpiaInput {
            primary: SpiaParams {
                tax_config: Some(mn_cfg.clone()),
                ..base_primary
            },
            partner: Some(partner),
            funding_order: FundingOrder::Optimal,
            override_annuity_share: Some(0.25),
        },
        None,
    )
    .expect("SPIA MN");
    assert!(
        spia_mn.selected.initial_after_tax_spia_income
            < spia_tx.selected.initial_after_tax_spia_income,
        "MN higher progressive tax must reduce initial after-tax SPIA income (${:.0} vs TX ${:.0})",
        spia_mn.selected.initial_after_tax_spia_income,
        spia_tx.selected.initial_after_tax_spia_income
    );

    // 2. Social Security Lab: TX (0% SS state tax) vs MN (taxes SS above phaseout).
    let ss_base = SocialSecurityLabInput {
        current_age: 62,
        target_retirement_age: 62,
        primary_claim_age: 67,
        primary_pia_monthly: 3_400.0,
        primary_sex: Sex::Male,
        primary_health_multiplier: 0.90,
        partner: Some(PartnerSsInput {
            current_age: 62,
            claim_age: 67,
            pia_monthly: 2_200.0,
            sex: Sex::Female,
            health_multiplier: 0.85,
        }),
        real_rate: 0.02,
        portfolio_real_return: 0.05,
        bridge_funding_mode: BridgeFundingMode::Portfolio,
        marginal_tax_rate: 0.15,
        state_tax_rate: 0.0,
        state_taxes_social_security: false,
        filing_status: Some(FilingStatus::Mfj),
        other_taxable_income: 120_000.0,
        benefit_cut_rate: 0.0,
        benefit_cut_start_age: None,
        tax_config: None,
    };

    let ss_tx = evaluate_social_security_lab(
        &SocialSecurityLabInput {
            tax_config: Some(tx_cfg),
            ..ss_base.clone()
        },
        None,
    )
    .expect("SS TX");
    let ss_mn = evaluate_social_security_lab(
        &SocialSecurityLabInput {
            tax_config: Some(mn_cfg),
            ..ss_base
        },
        None,
    )
    .expect("SS MN");

    assert!(
        ss_mn.effective_ss_tax_rate > ss_tx.effective_ss_tax_rate + 0.03,
        "MN progressive SS taxation ({:.2}%) should exceed TX ({:.2}%) at $120k other income",
        ss_mn.effective_ss_tax_rate * 100.0,
        ss_tx.effective_ss_tax_rate * 100.0
    );
    assert!(
        ss_mn.selected_expected_pv < ss_tx.selected_expected_pv,
        "MN after-tax SS PV (${:.0}) should be below TX (${:.0})",
        ss_mn.selected_expected_pv,
        ss_tx.selected_expected_pv
    );
}

#[cfg(feature = "schema")]
#[test]
fn retire_age_solver_and_five_goal_optimizer_generate_json_schemas() {
    let s_in = schemars::schema_for!(RetirementAgeSolverInput);
    let s_out = schemars::schema_for!(decision_engine::RetirementAgeSolverResult);
    let s_opt = schemars::schema_for!(decision_engine::optimizer::JointOptimizerResult);
    assert!(serde_json::to_string(&s_in)
        .unwrap()
        .contains("monteCarloBase"));
    assert!(serde_json::to_string(&s_out)
        .unwrap()
        .contains("pre59BridgeYearsFunded"));
    let opt_json = serde_json::to_string(&s_opt).unwrap();
    assert!(opt_json.contains("isCloseCall"));
    assert!(opt_json.contains("runnerUpGapPct"));
    assert!(opt_json.contains("earliestRetirementAgeOptimal"));
    assert!(opt_json.contains("tax_efficiency"));
    assert!(opt_json.contains("early_retirement"));
}

#[test]
fn spia_upfront_state_ltcg_tax_honors_state_code_and_single_life_evaluate_spia_matches_tax_config()
{
    // 1. Monte Carlo Taxable-funded SPIA upfront state LTCG tax honors state_code (CA/WA vs TX/MO).
    let make_spia_mc = |state_code: StateCode, stale_flat: f64| MonteCarloInput {
        current_invested_assets: 1_600_000.0,
        taxable_invested_assets: Some(1_600_000.0),
        retirement_pre_tax_assets: Some(0.0),
        retirement_roth_assets: Some(0.0),
        current_age: 65.0,
        target_retirement_age: 65.0,
        life_expectancy_age: 92.0,
        monthly_savings_contribution: 0.0,
        annual_retirement_spend: 70_000.0,
        social_security_monthly_est: 2_500.0,
        social_security_start_age: 67.0,
        simulations: Some(60),
        seed: Some(77),
        skip_sensitivity: true,
        tax_config: Some(TaxConfig {
            filing_status: FilingStatus::Single,
            regime_mode: TaxRegimeMode::Progressive,
            state_code: Some(state_code),
            state_tax_rate: stale_flat,
            embedded_gain_share: 0.50,
            ..TaxConfig::default()
        }),
        adopted_strategies: Some(AdoptedStrategies {
            spia: Some(AdoptedSpiaStrategy {
                enabled: true,
                purchase_age: 65,
                annuity_share: 0.50, // $800k funded from taxable -> $400k realized LTCG
                survivor_pct: 0.0,
                cola_mode: ColaMode::RealCpi,
                period_certain_years: 0,
                insurer_load: 0.05,
                funding_order: FundingOrder::TaxableFirst,
                primary_sex: Some(Sex::Unisex),
                partner_sex: None,
                primary_health_multiplier: Some(1.0),
                partner_health_multiplier: None,
            }),
            social_security: None,
            roth_conversion: None,
            contribution_mix: None,
        }),
        ..MonteCarloInput::default()
    };

    let tx_upfront = run_monte_carlo_retirement(&make_spia_mc(StateCode::TX, 0.0))
        .spia_summary
        .expect("TX SPIA executed")
        .upfront_tax_paid;
    let mo_upfront = run_monte_carlo_retirement(&make_spia_mc(StateCode::MO, 0.05))
        .spia_summary
        .expect("MO SPIA executed")
        .upfront_tax_paid;
    let ca_upfront = run_monte_carlo_retirement(&make_spia_mc(StateCode::CA, 0.0))
        .spia_summary
        .expect("CA SPIA executed")
        .upfront_tax_paid;
    let wa_upfront = run_monte_carlo_retirement(&make_spia_mc(StateCode::WA, 0.0))
        .spia_summary
        .expect("WA SPIA executed")
        .upfront_tax_paid;

    assert!(
        (mo_upfront - tx_upfront).abs() < 1.0,
        "MO exempts LTCG despite stale state_tax_rate=0.05 (MO ${mo_upfront:.0} vs TX ${tx_upfront:.0})"
    );
    assert!(
        ca_upfront > tx_upfront + 25_000.0,
        "CA progressive LTCG tax must apply to Taxable-funded SPIA even when state_tax_rate=0.0 (CA ${ca_upfront:.0} vs TX ${tx_upfront:.0})"
    );
    assert!(
        wa_upfront > tx_upfront + 5_000.0,
        "WA LTCG surtax above $278k must apply to $400k SPIA realized gain (WA ${wa_upfront:.0} vs TX ${tx_upfront:.0})"
    );

    // 2. Direct single-life `evaluate_spia` (via `build_lifecycle_context`) reflects TX vs MN tax_config.
    let single_base = SpiaParams {
        purchase_age: 65,
        sex: Sex::Female,
        health_multiplier: 0.72,
        traditional_balance: 700_000.0,
        taxable_balance: 150_000.0,
        roth_balance: 50_000.0,
        target_annual_spending: 95_000.0,
        ss_annual_real: 28_000.0,
        ss_start_age: 67,
        marginal_tax_rate: 0.15,
        ..SpiaParams::default()
    };
    let eval_tx = decision_engine::spia::evaluate_spia(
        &SpiaParams {
            tax_config: Some(TaxConfig {
                filing_status: FilingStatus::Single,
                regime_mode: TaxRegimeMode::Progressive,
                state_code: Some(StateCode::TX),
                ..TaxConfig::default()
            }),
            ..single_base.clone()
        },
        None,
        true,
    )
    .expect("direct single-life TX evaluate_spia");
    let eval_mn = decision_engine::spia::evaluate_spia(
        &SpiaParams {
            tax_config: Some(TaxConfig {
                filing_status: FilingStatus::Single,
                regime_mode: TaxRegimeMode::Progressive,
                state_code: Some(StateCode::MN),
                ..TaxConfig::default()
            }),
            ..single_base
        },
        None,
        true,
    )
    .expect("direct single-life MN evaluate_spia");

    // Full-SPIA strategy's initial after-tax income must be strictly lower in MN than TX.
    let full_tx = eval_tx
        .strategies
        .iter()
        .find(|s| s.strategy_id == decision_engine::types::StrategyId::FullSpia)
        .expect("full_spia TX");
    let full_mn = eval_mn
        .strategies
        .iter()
        .find(|s| s.strategy_id == decision_engine::types::StrategyId::FullSpia)
        .expect("full_spia MN");
    assert!(
        full_mn.initial_annual_real_income < full_tx.initial_annual_real_income - 2_000.0,
        "direct single-life evaluate_spia must apply MN progressive tax inside lifecycle context (MN ${:.0} vs TX ${:.0})",
        full_mn.initial_annual_real_income,
        full_tx.initial_annual_real_income
    );
    assert!(
        eval_mn.optimal.initial_after_tax_guaranteed_income
            < eval_tx.optimal.initial_after_tax_guaranteed_income,
        "direct single-life optimal lifecycle initial after-tax guaranteed income must reflect MN vs TX (MN ${:.0} vs TX ${:.0})",
        eval_mn.optimal.initial_after_tax_guaranteed_income,
        eval_tx.optimal.initial_after_tax_guaranteed_income
    );
}
