//! Comprehensive parity, property, and strategy-execution tests for
//! `decision_engine::monte_carlo` (`historical`, `guardrails`, `engine`).
//!
//! Includes bit-for-bit golden regression vectors generated directly from
//! `personal-finance/src/services/investments/{historical-returns,withdrawal-guardrails,monte-carlo-step,wealth-planning}.ts`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use decision_engine::monte_carlo::{
    apply_after_tax_withdrawal, blend_historical_year_return, compute_historical_stats,
    compute_portfolio_historical_returns, create_circular_block_bootstrap_state,
    evaluate_guyton_klinger_year, infer_historical_weights_from_return,
    project_pre_retirement_buckets, resolve_initial_tax_buckets, run_monte_carlo_retirement,
    run_monte_carlo_retirement_with_solver, sample_circular_block_year, ss_claim_factor,
    ss_spousal_reduction_factor, AnnualTaxSolver, AnnualTaxYearOutcome, AnnualTaxYearRequest,
    GuardrailAction, GuardrailYearInput, GuytonKlingerConfig, HistoricalPortfolioWeights,
    MonteCarloInput, Mulberry32, PlanningLifeEvent, ProgressiveTaxSolver, DEFAULT_BLOCK_SIZE_YEARS,
    DEFAULT_GUYTON_KLINGER_CONFIG, HISTORICAL_ANNUAL_REAL_RETURNS, HISTORICAL_END_YEAR,
    HISTORICAL_START_YEAR, HISTORICAL_YEARS,
};
use decision_engine::types::{
    AccountBalances, AdoptedRothConversionStrategy, AdoptedSocialSecurityStrategy,
    AdoptedSpiaStrategy, AdoptedStrategies, ColaMode, FilingStatus, FundingOrder, ReturnModelMode,
    Sex, TaxConfig, TaxRegimeMode, WithdrawalStrategyMode,
};

fn assert_close(label: &str, actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: expected {expected}, got {actual} (diff = {})",
        (actual - expected).abs()
    );
}

// ===========================================================================
// 1. Mulberry32 PRNG Bit-for-Bit Parity with JavaScript
// ===========================================================================

#[test]
fn mulberry32_matches_js_bit_for_bit() {
    let expected_42: [f64; 8] = [
        0.6011037519201636,
        0.44829055899754167,
        0.8524657934904099,
        0.6697340414393693,
        0.17481389874592423,
        0.5265925421845168,
        0.2732279943302274,
        0.6247446539346129,
    ];
    let mut rng_42 = Mulberry32::new(42);
    for (i, &exp) in expected_42.iter().enumerate() {
        let got = rng_42.next_f64();
        assert_eq!(
            got.to_bits(),
            exp.to_bits(),
            "seed 42 step {i}: got {got} vs expected {exp}"
        );
    }

    let expected_default: [f64; 5] = [
        0.02845785580575466,
        0.23895404138602316,
        0.2033751884009689,
        0.17913771863095462,
        0.4072091004345566,
    ];
    let mut rng_def = Mulberry32::new(20_261_118);
    for (i, &exp) in expected_default.iter().enumerate() {
        let got = rng_def.next_f64();
        assert_eq!(
            got.to_bits(),
            exp.to_bits(),
            "seed 20261118 step {i}: got {got} vs expected {exp}"
        );
    }
}

// ===========================================================================
// 2. Historical 1928–2025 Returns Table, Blending, Stats & Circular Bootstrap
// ===========================================================================

#[test]
fn historical_1928_2025_table_and_stats_match_typescript() {
    assert_eq!(HISTORICAL_START_YEAR, 1928);
    assert_eq!(HISTORICAL_END_YEAR, 2025);
    assert_eq!(HISTORICAL_YEARS, 98);
    assert_eq!(DEFAULT_BLOCK_SIZE_YEARS, 3);
    assert_eq!(HISTORICAL_ANNUAL_REAL_RETURNS.len(), 98);
    assert_eq!(HISTORICAL_ANNUAL_REAL_RETURNS[0].year, 1928);
    assert_eq!(HISTORICAL_ANNUAL_REAL_RETURNS[97].year, 2025);

    for (idx, row) in HISTORICAL_ANNUAL_REAL_RETURNS.iter().enumerate() {
        assert_eq!(row.year, 1928 + idx as u16);
    }

    // 2022 simultaneous equity & 10Y Treasury inflation shock
    let r2022 = HISTORICAL_ANNUAL_REAL_RETURNS[2022 - 1928];
    assert_eq!(r2022.year, 2022);
    assert_eq!(r2022.us_equity, -0.230);
    assert_eq!(r2022.bond, -0.228);

    // 100% US equity stats parity with TS
    let w_eq = HistoricalPortfolioWeights {
        equity_weight: 1.0,
        bond_weight: 0.0,
        cash_weight: 0.0,
        intl_equity_share: Some(0.0),
        ..Default::default()
    };
    let stats_eq = compute_historical_stats(&compute_portfolio_historical_returns(&w_eq));
    assert_eq!(stats_eq.arithmetic_mean_pct, 8.6);
    assert_eq!(stats_eq.geometric_mean_pct, 6.77);
    assert_eq!(stats_eq.volatility_pct, 19.3);
    assert_eq!(stats_eq.worst_year_pct, -38.1);
    assert_eq!(stats_eq.best_year_pct, 53.4);
    assert_eq!(stats_eq.worst_three_year_cumulative_pct, -54.84);

    // 80/20 global (30% intl) stats parity with TS
    let w_8020 = HistoricalPortfolioWeights {
        equity_weight: 0.8,
        bond_weight: 0.2,
        cash_weight: 0.0,
        intl_equity_share: Some(0.3),
        leverage_ratio: Some(1.0),
        ..Default::default()
    };
    let stats_8020 = compute_historical_stats(&compute_portfolio_historical_returns(&w_8020));
    assert_eq!(stats_8020.arithmetic_mean_pct, 6.71);
    assert_eq!(stats_8020.geometric_mean_pct, 5.69);
    assert_eq!(stats_8020.volatility_pct, 14.42);
    assert_eq!(stats_8020.worst_year_pct, -28.46);
    assert_eq!(stats_8020.best_year_pct, 39.46);
    assert_eq!(stats_8020.worst_three_year_cumulative_pct, -40.39);

    // Return-stacked 145% leverage + managed futures + unclassified proxy
    let w_stacked = HistoricalPortfolioWeights {
        equity_weight: 0.9,
        bond_weight: 0.3,
        cash_weight: 0.0,
        managed_futures_weight: Some(0.2),
        unclassified_weight: Some(0.05),
        intl_equity_share: Some(0.25),
        leverage_ratio: Some(1.45),
    };
    let r_stacked = compute_portfolio_historical_returns(&w_stacked);
    let stats_stacked = compute_historical_stats(&r_stacked);
    assert_eq!(stats_stacked.arithmetic_mean_pct, 8.17);
    assert_eq!(stats_stacked.geometric_mean_pct, 6.79);
    assert_eq!(stats_stacked.volatility_pct, 16.84);
    assert_eq!(stats_stacked.worst_year_pct, -32.55);
    assert_eq!(stats_stacked.best_year_pct, 46.72);
    assert_eq!(stats_stacked.worst_three_year_cumulative_pct, -48.39);
    assert_close("stacked 2022", r_stacked[2022 - 1928], -0.2590075, 1e-12);
    assert_close("stacked 2008", r_stacked[2008 - 1928], -0.2841775, 1e-12);

    // Clamp extreme negative return to -0.95
    let extreme = blend_historical_year_return(
        &HISTORICAL_ANNUAL_REAL_RETURNS[1931 - 1928],
        &HistoricalPortfolioWeights {
            equity_weight: 4.0,
            bond_weight: 0.0,
            cash_weight: 0.0,
            intl_equity_share: Some(0.0),
            leverage_ratio: Some(4.0),
            ..Default::default()
        },
    );
    assert_eq!(extreme, -0.95);
}

#[test]
fn infer_historical_weights_and_circular_block_bootstrap_match_typescript() {
    let w_low = infer_historical_weights_from_return(1.25);
    assert_eq!(w_low.equity_weight, 0.0);
    assert_eq!(w_low.bond_weight, 0.5);
    assert_eq!(w_low.cash_weight, 0.5);
    assert_eq!(w_low.intl_equity_share, Some(0.3));
    assert_eq!(w_low.leverage_ratio, Some(1.0));

    let w_mid = infer_historical_weights_from_return(5.5);
    assert_eq!(w_mid.equity_weight, 0.778);
    assert_eq!(w_mid.bond_weight, 0.222);
    assert_eq!(w_mid.cash_weight, 0.0);

    // Exact 5-step circular block progression matching TS golden vector
    let w_8020 = HistoricalPortfolioWeights {
        equity_weight: 0.8,
        bond_weight: 0.2,
        cash_weight: 0.0,
        intl_equity_share: Some(0.3),
        leverage_ratio: Some(1.0),
        ..Default::default()
    };
    let mut bs = create_circular_block_bootstrap_state(6, &w_8020, 3);
    let mut rng = Mulberry32::new(99);
    let mut rb = vec![0.0; 6];
    let mut cb = vec![0.0; 6];

    let expected_indices: [[usize; 6]; 5] = [
        [25, 78, 53, 67, 0, 80],
        [26, 79, 54, 68, 1, 81],
        [27, 80, 55, 69, 2, 82],
        [1, 10, 38, 65, 35, 6],
        [2, 11, 39, 66, 36, 7],
    ];
    let expected_r0 = [
        0.03096,
        0.39464000000000005,
        0.21283999999999997,
        -0.06727999999999999,
        -0.13296,
    ];
    let expected_c0 = [0.007, -0.007, 0.004, 0.006, -0.064];

    for step in 0..5 {
        let mut draw = || rng.next_f64();
        sample_circular_block_year(&mut bs, &mut draw, &mut rb, &mut cb);
        assert_eq!(bs.indices, expected_indices[step], "step {step} indices");
        assert_close("r0", rb[0], expected_r0[step], 1e-12);
        assert_close("c0", cb[0], expected_c0[step], 1e-12);
    }
}

// ===========================================================================
// 3. Guyton-Klinger Guardrails Parity
// ===========================================================================

#[test]
fn guyton_klinger_rules_match_typescript_exactly() {
    assert_eq!(DEFAULT_GUYTON_KLINGER_CONFIG.upper_guardrail_pct, 0.2);
    assert_eq!(DEFAULT_GUYTON_KLINGER_CONFIG.lower_guardrail_pct, 0.2);
    assert_eq!(
        DEFAULT_GUYTON_KLINGER_CONFIG.capital_preservation_min_remaining_years,
        15
    );

    // 1. Capital Preservation: rate 5.0% > 4.8% (1.2 * 4%) with 25 yrs left -> -10%
    let cap_pres = evaluate_guyton_klinger_year(&GuardrailYearInput {
        current_real_spend: 50_000.0,
        base_annual_spend: None,
        guaranteed_income: 0.0,
        portfolio_balance: 1_000_000.0,
        initial_withdrawal_rate: 0.04,
        previous_year_real_return: 0.02,
        inflation_rate: 0.03,
        years_remaining: 25,
        config: None,
    });
    assert!(cap_pres.capital_preservation_cut);
    assert!(!cap_pres.inflation_frozen);
    assert!(!cap_pres.prosperity_raise);
    assert_eq!(cap_pres.action, GuardrailAction::CapitalPreservation);
    assert_close(
        "cap_pres spend",
        cap_pres.adjusted_real_spend,
        45_000.0,
        1e-6,
    );

    // Capital Preservation does NOT trigger when <= 15 years remain
    let late_plan = evaluate_guyton_klinger_year(&GuardrailYearInput {
        current_real_spend: 50_000.0,
        base_annual_spend: None,
        guaranteed_income: 0.0,
        portfolio_balance: 1_000_000.0,
        initial_withdrawal_rate: 0.04,
        previous_year_real_return: 0.02,
        inflation_rate: 0.03,
        years_remaining: 15,
        config: None,
    });
    assert!(!late_plan.capital_preservation_cut);
    assert_eq!(late_plan.action, GuardrailAction::None);
    assert_eq!(late_plan.adjusted_real_spend, 50_000.0);

    // 2. Prosperity Rule: rate 3.0% < 3.2% (0.8 * 4%) -> +10%
    let prosperity = evaluate_guyton_klinger_year(&GuardrailYearInput {
        current_real_spend: 45_000.0,
        base_annual_spend: Some(45_000.0),
        guaranteed_income: 0.0,
        portfolio_balance: 1_500_000.0,
        initial_withdrawal_rate: 0.04,
        previous_year_real_return: 0.14,
        inflation_rate: 0.025,
        years_remaining: 22,
        config: None,
    });
    assert!(prosperity.prosperity_raise);
    assert_eq!(prosperity.action, GuardrailAction::Prosperity);
    assert_close(
        "prosperity spend",
        prosperity.adjusted_real_spend,
        49_500.0,
        1e-6,
    );

    // Prosperity cap respected (cap = max(spend, baseAnnualSpend) * maxSpendMultiplier)
    let capped = evaluate_guyton_klinger_year(&GuardrailYearInput {
        current_real_spend: 50_000.0,
        base_annual_spend: Some(50_000.0),
        guaranteed_income: 0.0,
        portfolio_balance: 10_000_000.0,
        initial_withdrawal_rate: 0.04,
        previous_year_real_return: 0.20,
        inflation_rate: 0.025,
        years_remaining: 20,
        config: Some(GuytonKlingerConfig {
            max_spend_multiplier: 1.05,
            ..DEFAULT_GUYTON_KLINGER_CONFIG
        }),
    });
    assert!(capped.prosperity_raise);
    assert_close("capped spend", capped.adjusted_real_spend, 52_500.0, 1e-6);

    // 3. Inflation Freeze: negative prior real return + rate 4.4% > 4.0% (below 4.8%) -> skip inflation
    let freeze = evaluate_guyton_klinger_year(&GuardrailYearInput {
        current_real_spend: 44_000.0,
        base_annual_spend: None,
        guaranteed_income: 0.0,
        portfolio_balance: 1_000_000.0,
        initial_withdrawal_rate: 0.04,
        previous_year_real_return: -0.12,
        inflation_rate: 0.04,
        years_remaining: 25,
        config: None,
    });
    assert!(freeze.inflation_frozen);
    assert!(!freeze.capital_preservation_cut);
    assert_eq!(freeze.action, GuardrailAction::InflationFreeze);
    assert_close(
        "freeze spend",
        freeze.adjusted_real_spend,
        44_000.0 / 1.04,
        1e-6,
    );

    // 4. Both Inflation Freeze AND Capital Preservation can fire in a severe downturn
    let severe = evaluate_guyton_klinger_year(&GuardrailYearInput {
        current_real_spend: 60_000.0,
        base_annual_spend: None,
        guaranteed_income: 0.0,
        portfolio_balance: 1_000_000.0,
        initial_withdrawal_rate: 0.04,
        previous_year_real_return: -0.20,
        inflation_rate: 0.05,
        years_remaining: 25,
        config: None,
    });
    assert!(severe.inflation_frozen);
    assert!(severe.capital_preservation_cut);
    assert_eq!(severe.action, GuardrailAction::CapitalPreservation);
    assert_close(
        "severe spend",
        severe.adjusted_real_spend,
        (60_000.0 / 1.05) * 0.9,
        1e-6,
    );
}

// ===========================================================================
// 4. Full Monte Carlo Bit-for-Bit Parity with personal-finance TypeScript
// ===========================================================================

#[test]
fn monte_carlo_parametric_single_with_sensitivity_matches_typescript() {
    let input = MonteCarloInput {
        current_invested_assets: 400_000.0,
        current_age: 35.0,
        target_retirement_age: 60.0,
        life_expectancy_age: 90.0,
        monthly_savings_contribution: 3_000.0,
        annual_retirement_spend: 80_000.0,
        social_security_monthly_est: 2_000.0,
        social_security_start_age: 67.0,
        expected_real_return_pct: 5.5,
        return_volatility_pct: 12.0,
        safe_withdrawal_rate_pct: 4.0,
        simulations: Some(300),
        seed: Some(42),
        current_year: Some(2026),
        ..Default::default()
    };

    let res = run_monte_carlo_retirement(&input);
    assert_eq!(res.gross_fi_number, 2_000_000.0);
    assert_eq!(res.fi_number, 1_523_146.0);
    assert_eq!(res.fi_waterfall.guaranteed_income_offset, 600_000.0);
    assert_eq!(res.fi_waterfall.pre_ss_bridge_reserve, 123_146.0);
    assert_eq!(res.fi_waterfall.life_events_pv_impact, 0.0);
    assert_eq!(res.fi_waterfall.annual_guaranteed_income, 24_000.0);
    assert_eq!(res.fi_waterfall.net_annual_withdrawal_post_ss, 56_000.0);
    assert_eq!(res.lean_fi_number, 1_023_146.0);
    assert_eq!(res.fat_fi_number, 2_023_146.0);
    assert_eq!(res.fi_progress_pct, 26.3);
    assert_eq!(res.gross_fi_progress_pct, 20.0);
    assert_eq!(res.after_tax_invested_assets, 400_000.0);
    assert_eq!(res.after_tax_fi_progress_pct, 26.3);
    assert_eq!(res.coast_fi_number, 399_420.0);
    assert!(res.is_coast_fi_reached);
    assert_eq!(res.projected_fi_age_p50, Some(50));
    assert_eq!(res.projected_fi_year_p50, Some(2041));
    assert_eq!(res.projected_fi_age_p25, Some(54));
    assert_eq!(res.projected_fi_age_p75, Some(47));
    assert_eq!(res.years_to_fi_p50, Some(15));
    assert_eq!(res.success_rate_pct, 96.0);
    assert_eq!(res.median_at_retirement, 2_975_048.0);
    assert_eq!(res.median_at_end, 7_984_861.0);
    assert_eq!(res.p10_at_end, 1_423_571.0);
    assert_eq!(res.p90_at_end, 25_163_179.0);
    assert_eq!(res.return_model, ReturnModelMode::Parametric);
    assert_eq!(res.withdrawal_strategy, WithdrawalStrategyMode::FixedReal);
    assert_eq!(res.tax_mode, TaxRegimeMode::Flat);
    assert!(res.historical_data_span.is_none());
    assert!(res.guardrails.is_none());

    assert_eq!(res.series.len(), 56);
    assert_eq!(res.series[0].age, 35);
    assert_eq!(res.series[0].year, 2026);
    assert_eq!(res.series[0].p10, 400_000.0);
    assert_eq!(res.series[0].p90, 400_000.0);
    assert_eq!(res.series[25].age, 60);
    assert_eq!(res.series[25].year, 2051);
    assert_eq!(res.series[25].p10, 1_709_794.0);
    assert_eq!(res.series[25].p50, 2_975_048.0);
    assert_eq!(res.series[25].p90, 5_585_073.0);
    assert_eq!(res.series[55].age, 90);
    assert_eq!(res.series[55].year, 2081);
    assert_eq!(res.series[55].p50, 7_984_861.0);

    let sens = res.sensitivity.expect("sensitivity matrix computed");
    assert_eq!(sens.spend_minus_15.fi_number, 1_223_146.0);
    assert_eq!(sens.spend_minus_15.success_rate_pct, 98.0);
    assert_eq!(sens.spend_minus_15.fi_age_p50, Some(47));
    assert_eq!(sens.spend_minus_15.median_at_retirement, 2_970_818.0);
    assert_eq!(sens.spend_plus_15.fi_number, 1_823_146.0);
    assert_eq!(sens.spend_plus_15.success_rate_pct, 92.0);
    assert_eq!(sens.spend_plus_15.fi_age_p50, Some(53));
    assert_eq!(sens.retire_3_yrs_earlier.fi_number, 1_571_380.0);
    assert_eq!(sens.retire_3_yrs_earlier.success_rate_pct, 89.5);
    assert_eq!(sens.retire_3_yrs_later.fi_number, 1_466_507.0);
    assert_eq!(sens.retire_3_yrs_later.success_rate_pct, 98.5);
    assert_eq!(sens.swr_35_fi_number, 1_723_146.0);
    assert_eq!(sens.swr_45_fi_number, 1_367_590.0);
}

#[test]
fn monte_carlo_couple_life_events_and_pre_tax_drag_match_typescript() {
    // Direct drawdown waterfall unit check
    let (rem_t, rem_pt, rem_rt) =
        apply_after_tax_withdrawal(20_000.0, 50_000.0, 100_000.0, 100_000.0, 0.2);
    assert_close("rem_t", rem_t, 0.0, 1e-6);
    assert_close("rem_pt", rem_pt, 0.0, 1e-6);
    assert_close("rem_rt", rem_rt, 60_000.0, 1e-6);

    // Couple with healthcare outflow + mortgage payoff + pre-tax haircut (TS scenario s2)
    let s2 = run_monte_carlo_retirement(&MonteCarloInput {
        current_invested_assets: 800_000.0,
        retirement_pre_tax_assets: Some(500_000.0),
        effective_retirement_tax_rate_pct: Some(20.0),
        current_age: 40.0,
        partner_age: Some(38.0),
        target_retirement_age: 58.0,
        life_expectancy_age: 90.0,
        monthly_savings_contribution: 2_500.0,
        annual_retirement_spend: 90_000.0,
        social_security_monthly_est: 2_000.0,
        social_security_start_age: 67.0,
        partner_social_security_monthly_est: Some(1_500.0),
        partner_social_security_start_age: Some(67.0),
        expected_real_return_pct: 5.5,
        return_volatility_pct: 12.0,
        safe_withdrawal_rate_pct: 4.0,
        life_events: Some(vec![
            PlanningLifeEvent {
                id: "hc".into(),
                name: "Pre-Medicare Healthcare".into(),
                start_age: 60,
                end_age: 64,
                annual_amount: -18_000.0,
                enabled: true,
            },
            PlanningLifeEvent {
                id: "mtg".into(),
                name: "Mortgage Paid Off".into(),
                start_age: 62,
                end_age: 90,
                annual_amount: 24_000.0,
                enabled: true,
            },
        ]),
        simulations: Some(300),
        seed: Some(101),
        skip_sensitivity: true,
        current_year: Some(2026),
        ..Default::default()
    });
    assert_eq!(s2.fi_number, 1_269_449.0);
    assert_eq!(s2.fi_waterfall.guaranteed_income_offset, 1_050_000.0);
    assert_eq!(s2.fi_waterfall.pre_ss_bridge_reserve, 295_513.0);
    assert_eq!(s2.fi_waterfall.life_events_pv_impact, -226_064.0);
    assert_eq!(s2.after_tax_invested_assets, 700_000.0);
    assert_eq!(s2.coast_fi_number, 484_251.0);
    assert_eq!(s2.projected_fi_age_p50, Some(47));
    assert_eq!(s2.success_rate_pct, 98.7);
    assert_eq!(s2.median_at_retirement, 2_684_402.0);
    assert_eq!(s2.median_at_end, 8_026_734.0);
    assert_eq!(s2.p10_at_end, 1_669_187.0);
    assert_eq!(s2.p90_at_end, 27_623_235.0);

    // All-Pre-Tax 22% tax drag scenario (TS scenario sPreTax)
    let s_pre_tax = run_monte_carlo_retirement(&MonteCarloInput {
        current_invested_assets: 1_200_000.0,
        taxable_invested_assets: Some(0.0),
        retirement_pre_tax_assets: Some(1_200_000.0),
        retirement_roth_assets: Some(0.0),
        current_age: 60.0,
        target_retirement_age: 60.0,
        life_expectancy_age: 90.0,
        monthly_savings_contribution: 0.0,
        annual_retirement_spend: 68_000.0,
        social_security_monthly_est: 1_500.0,
        social_security_start_age: 67.0,
        expected_real_return_pct: 5.0,
        return_volatility_pct: 12.0,
        safe_withdrawal_rate_pct: 4.0,
        effective_retirement_tax_rate_pct: Some(22.0),
        simulations: Some(500),
        seed: Some(20_261_217),
        skip_sensitivity: true,
        current_year: Some(2026),
        ..Default::default()
    });
    assert_eq!(s_pre_tax.fi_number, 1_343_619.0);
    assert_eq!(s_pre_tax.after_tax_invested_assets, 936_000.0);
    assert_eq!(s_pre_tax.success_rate_pct, 47.8);
    assert_eq!(s_pre_tax.median_at_end, 0.0);
    assert_eq!(s_pre_tax.p90_at_end, 3_165_480.0);
    let tax_sum = s_pre_tax.tax_summary.expect("tax summary populated");
    assert!(tax_sum.median_lifetime_federal_tax > 100_000.0);
}

#[test]
fn monte_carlo_block_bootstrap_fixed_and_guardrails_match_typescript() {
    let stressed_base = MonteCarloInput {
        current_invested_assets: 1_200_000.0,
        current_age: 60.0,
        target_retirement_age: 60.0,
        life_expectancy_age: 90.0,
        monthly_savings_contribution: 0.0,
        annual_retirement_spend: 60_000.0,
        social_security_monthly_est: 0.0,
        social_security_start_age: 67.0,
        expected_real_return_pct: 5.5,
        return_volatility_pct: 12.0,
        safe_withdrawal_rate_pct: 4.5,
        return_model: Some(ReturnModelMode::BlockBootstrap),
        portfolio_weights: Some(HistoricalPortfolioWeights {
            equity_weight: 0.7,
            bond_weight: 0.3,
            cash_weight: 0.0,
            intl_equity_share: Some(0.3),
            ..Default::default()
        }),
        simulations: Some(500),
        seed: Some(20_261_218),
        skip_sensitivity: true,
        current_year: Some(2026),
        ..Default::default()
    };

    let fixed = run_monte_carlo_retirement(&MonteCarloInput {
        withdrawal_strategy: Some(WithdrawalStrategyMode::FixedReal),
        ..stressed_base.clone()
    });
    assert_eq!(fixed.return_model, ReturnModelMode::BlockBootstrap);
    let span = fixed.historical_data_span.expect("historical span set");
    assert_eq!(span.start_year, 1928);
    assert_eq!(span.end_year, 2025);
    assert_eq!(span.years, 98);
    assert_eq!(span.block_size_years, 3);
    assert_eq!(fixed.success_rate_pct, 79.2);
    assert_eq!(fixed.median_at_end, 1_404_301.0);
    assert_eq!(fixed.p10_at_end, 0.0);
    assert_eq!(fixed.p90_at_end, 6_277_128.0);
    assert_eq!(fixed.projected_fi_age_p50, Some(80));
    assert!(fixed.guardrails.is_none());

    let guard = run_monte_carlo_retirement(&MonteCarloInput {
        withdrawal_strategy: Some(WithdrawalStrategyMode::Guardrails),
        ..stressed_base
    });
    assert_eq!(
        guard.withdrawal_strategy,
        WithdrawalStrategyMode::Guardrails
    );
    // Essential spending floor (75% default = $45,000) prevents unrealistic cuts while
    // still lifting plan odds meaningfully above fixed real spending.
    assert!(guard.success_rate_pct > fixed.success_rate_pct);
    assert!(guard.success_rate_pct < 99.6);

    let gr = guard.guardrails.expect("guardrails summary present");
    assert_eq!(gr.guardrail_success_rate, guard.success_rate_pct);
    assert!(
        gr.p10_annual_spending_floor >= 45_000.0 - 1.0,
        "guardrails P10 floor must respect 75% default essential floor ($45k), got {}",
        gr.p10_annual_spending_floor
    );
    assert!(gr.median_annual_spending_floor >= 45_000.0 - 1.0);
    assert!(gr.avg_cut_years > 0.0);
    assert!(gr.avg_raise_years > 0.0);
    assert!(gr.pct_paths_with_any_cut > 0.0);

    // Both explicit essential_annual_spend ($90k) and the 75% default floor ($75k) prevent
    // an underfunded age-38 retirement from slashing spending to poverty levels and faking
    // ~97% success.
    let early_base = MonteCarloInput {
        current_invested_assets: 1_270_000.0,
        current_age: 38.0,
        target_retirement_age: 38.0,
        life_expectancy_age: 92.0,
        monthly_savings_contribution: 0.0,
        annual_retirement_spend: 100_000.0,
        social_security_monthly_est: 2_800.0,
        social_security_start_age: 70.0,
        partner_age: Some(38.0),
        partner_social_security_monthly_est: Some(2_000.0),
        partner_social_security_start_age: Some(70.0),
        expected_real_return_pct: 5.5,
        return_volatility_pct: 12.0,
        safe_withdrawal_rate_pct: 4.0,
        return_model: Some(ReturnModelMode::BlockBootstrap),
        withdrawal_strategy: Some(WithdrawalStrategyMode::Guardrails),
        simulations: Some(300),
        seed: Some(42),
        skip_sensitivity: true,
        ..Default::default()
    };
    let early_default_floor = run_monte_carlo_retirement(&early_base);
    assert!(
        early_default_floor.success_rate_pct < 75.0,
        "underfunded age-38 retirement with default 75% floor must fail honestly, got {}%",
        early_default_floor.success_rate_pct
    );
    let early_explicit_floor = run_monte_carlo_retirement(&MonteCarloInput {
        essential_annual_spend: Some(90_000.0),
        ..early_base.clone()
    });
    assert!(
        early_explicit_floor.success_rate_pct < early_default_floor.success_rate_pct,
        "higher essential floor ($90k vs $75k default) should further lower odds: {} vs {}",
        early_explicit_floor.success_rate_pct,
        early_default_floor.success_rate_pct
    );

    // On a surviving plan, explicit essential_annual_spend ($90k on $100k) strictly bounds
    // guardrail spending cuts at or above the essential floor.
    let funded_explicit = run_monte_carlo_retirement(&MonteCarloInput {
        current_invested_assets: 2_800_000.0,
        current_age: 48.0,
        target_retirement_age: 48.0,
        essential_annual_spend: Some(90_000.0),
        ..early_base
    });
    let funded_gr = funded_explicit
        .guardrails
        .expect("funded guardrails summary present");
    assert!(
        funded_explicit.success_rate_pct >= 90.0,
        "funded age-48 plan should survive P10, got {}%",
        funded_explicit.success_rate_pct
    );
    assert!(
        funded_gr.p10_annual_spending_floor >= 90_000.0 - 1.0,
        "surviving guardrails P10 floor must never cut below essential_annual_spend ($90k), got {}",
        funded_gr.p10_annual_spending_floor
    );
}

#[test]
fn skip_series_and_skip_simulation_preserve_exact_parity() {
    let base = MonteCarloInput {
        current_invested_assets: 550_000.0,
        retirement_pre_tax_assets: Some(350_000.0),
        effective_retirement_tax_rate_pct: Some(18.0),
        current_age: 38.0,
        partner_age: Some(36.0),
        target_retirement_age: 58.0,
        life_expectancy_age: 92.0,
        monthly_savings_contribution: 3_500.0,
        annual_retirement_spend: 95_000.0,
        social_security_monthly_est: 2_200.0,
        social_security_start_age: 67.0,
        partner_social_security_monthly_est: Some(1_800.0),
        partner_social_security_start_age: Some(67.0),
        simulations: Some(250),
        seed: Some(1337),
        skip_sensitivity: true,
        ..Default::default()
    };

    let full = run_monte_carlo_retirement(&base);
    let fast = run_monte_carlo_retirement(&MonteCarloInput {
        skip_series: true,
        ..base.clone()
    });
    assert!(fast.series.is_empty());
    assert_eq!(fast.fi_number, full.fi_number);
    assert_eq!(fast.success_rate_pct, full.success_rate_pct);
    assert_eq!(fast.median_at_retirement, full.median_at_retirement);
    assert_eq!(fast.median_at_end, full.median_at_end);
    assert_eq!(fast.p10_at_end, full.p10_at_end);
    assert_eq!(fast.p90_at_end, full.p90_at_end);
    assert_eq!(
        fast.projected_buckets_at_retirement,
        full.projected_buckets_at_retirement
    );

    let det = run_monte_carlo_retirement(&MonteCarloInput {
        skip_simulation: true,
        ..base
    });
    assert!(det.series.is_empty());
    assert!(det.tax_summary.is_none());
    assert!(det.projected_buckets_at_retirement.is_none());
    assert_eq!(det.fi_waterfall, full.fi_waterfall);
    assert_eq!(det.coast_fi_number, full.coast_fi_number);
    assert_eq!(
        det.after_tax_invested_assets,
        full.after_tax_invested_assets
    );
}

// ===========================================================================
// 5. Pre-Retirement 3-Bucket Projector (P25 / P50 / P75)
// ===========================================================================

#[test]
fn pre_retirement_buckets_ordering_explicit_contributions_and_mc_consistency() {
    let input = MonteCarloInput {
        current_invested_assets: 500_000.0,
        retirement_pre_tax_assets: Some(250_000.0),
        taxable_invested_assets: Some(150_000.0),
        retirement_roth_assets: Some(100_000.0),
        current_age: 40.0,
        target_retirement_age: 60.0,
        life_expectancy_age: 92.0,
        monthly_savings_contribution: 5_000.0, // $60k/yr total
        annual_pre_tax_contribution: Some(23_500.0),
        annual_roth_contribution: Some(11_500.0),
        // taxable omitted -> auto-routes remaining $25,000/yr to taxable!
        annual_taxable_contribution: None,
        return_model: Some(ReturnModelMode::BlockBootstrap),
        portfolio_weights: Some(HistoricalPortfolioWeights {
            equity_weight: 0.8,
            bond_weight: 0.2,
            cash_weight: 0.0,
            intl_equity_share: Some(0.3),
            ..Default::default()
        }),
        effective_retirement_tax_rate_pct: Some(0.0), // Even at 0%, projector preserves all 3 buckets!
        tax_config: Some(TaxConfig {
            regime_mode: TaxRegimeMode::Progressive,
            ..Default::default()
        }),
        simulations: Some(400),
        seed: Some(777),
        skip_sensitivity: true,
        ..Default::default()
    };

    let proj = project_pre_retirement_buckets(&input, None);
    assert!(proj.p25.traditional < proj.p50.traditional);
    assert!(proj.p50.traditional < proj.p75.traditional);
    assert!(proj.p25.taxable < proj.p50.taxable);
    assert!(proj.p50.taxable < proj.p75.taxable);
    assert!(proj.p25.roth < proj.p50.roth);
    assert!(proj.p50.roth < proj.p75.roth);
    assert!(proj.p25.total() < proj.p50.total());
    assert!(proj.p50.total() < proj.p75.total());
    // All 3 buckets grew substantially over 20 years
    assert!(proj.p50.traditional > 1_000_000.0);
    assert!(proj.p50.taxable > 800_000.0);
    assert!(proj.p50.roth > 450_000.0);

    // Matches `projected_buckets_at_retirement` emitted by full Monte Carlo run!
    let mc = run_monte_carlo_retirement(&input);
    assert_eq!(mc.projected_buckets_at_retirement, Some(proj));

    // Later target age (65 vs 60) yields strictly higher P50 across all 3 buckets
    let proj_65 = project_pre_retirement_buckets(&input, Some(65));
    assert!(proj_65.p50.traditional > proj.p50.traditional);
    assert!(proj_65.p50.taxable > proj.p50.taxable);
    assert!(proj_65.p50.roth > proj.p50.roth);

    // Zero horizon (target_age == current_age) returns exact initial balances
    let proj_now = project_pre_retirement_buckets(&input, Some(40));
    assert_eq!(proj_now.p25, proj_now.p50);
    assert_eq!(proj_now.p50, proj_now.p75);
    assert_eq!(proj_now.p50.traditional, 250_000.0);
    assert_eq!(proj_now.p50.taxable, 150_000.0);
    assert_eq!(proj_now.p50.roth, 100_000.0);
}

// ===========================================================================
// 6. Native adoptedStrategies Execution (Social Security, SPIA, Roth)
// ===========================================================================

#[test]
fn adopted_social_security_claiming_spousal_and_survivor_rules() {
    assert_close("age 62 factor", ss_claim_factor(62), 0.70, 1e-12);
    assert_close("age 64 factor", ss_claim_factor(64), 0.80, 1e-12);
    assert_close("age 67 factor", ss_claim_factor(67), 1.00, 1e-12);
    assert_close("age 70 factor", ss_claim_factor(70), 1.24, 1e-12);
    assert_close(
        "spousal 62 factor",
        ss_spousal_reduction_factor(62),
        0.65,
        1e-12,
    );
    assert_close(
        "spousal 67 factor",
        ss_spousal_reduction_factor(67),
        1.00,
        1e-12,
    );
    assert_close(
        "spousal 70 factor",
        ss_spousal_reduction_factor(70),
        1.00,
        1e-12,
    );

    let base = MonteCarloInput {
        current_invested_assets: 1_200_000.0,
        current_age: 62.0,
        target_retirement_age: 62.0,
        life_expectancy_age: 95.0,
        monthly_savings_contribution: 0.0,
        annual_retirement_spend: 72_000.0,
        social_security_monthly_est: 0.0,
        social_security_start_age: 67.0,
        return_model: Some(ReturnModelMode::BlockBootstrap),
        portfolio_weights: Some(HistoricalPortfolioWeights {
            equity_weight: 0.6,
            bond_weight: 0.4,
            cash_weight: 0.0,
            intl_equity_share: Some(0.3),
            ..Default::default()
        }),
        simulations: Some(400),
        seed: Some(20_261_222),
        skip_sensitivity: true,
        ..Default::default()
    };

    let claim_62 = run_monte_carlo_retirement(&MonteCarloInput {
        adopted_strategies: Some(AdoptedStrategies {
            social_security: Some(AdoptedSocialSecurityStrategy {
                enabled: true,
                primary_claim_age: 62,
                partner_claim_age: None,
                primary_pia_monthly: 3_000.0,
                partner_pia_monthly: 0.0,
            }),
            ..Default::default()
        }),
        ..base.clone()
    });
    let claim_70 = run_monte_carlo_retirement(&MonteCarloInput {
        adopted_strategies: Some(AdoptedStrategies {
            social_security: Some(AdoptedSocialSecurityStrategy {
                enabled: true,
                primary_claim_age: 70,
                partner_claim_age: None,
                primary_pia_monthly: 3_000.0,
                partner_pia_monthly: 0.0,
            }),
            ..Default::default()
        }),
        ..base.clone()
    });

    // Claiming at 62 = $25,200/yr; claiming at 70 = $44,640/yr (+77% annual floor!)
    assert_eq!(claim_62.fi_waterfall.annual_guaranteed_income, 25_200.0);
    assert_eq!(claim_70.fi_waterfall.annual_guaranteed_income, 44_640.0);
    assert!(
        claim_70.fi_waterfall.pre_ss_bridge_reserve > claim_62.fi_waterfall.pre_ss_bridge_reserve
    );
    // Over a 33-year horizon to age 95, delaying to 70 materially improves longevity success
    assert!(claim_70.success_rate_pct > claim_62.success_rate_pct);

    // Couple spousal top-up: primary PIA $3,000 (70 -> $44,640), partner PIA $1,000 (67 -> $12,000 + $6,000 spousal = $18,000) -> $62,640/yr
    let couple_ss = run_monte_carlo_retirement(&MonteCarloInput {
        partner_age: Some(65.0), // Partner is 3 yrs older -> hits age 95 at primary 92, triggering survivor step-up for primary ages 93..=95!
        adopted_strategies: Some(AdoptedStrategies {
            social_security: Some(AdoptedSocialSecurityStrategy {
                enabled: true,
                primary_claim_age: 70,
                partner_claim_age: Some(67),
                primary_pia_monthly: 3_000.0,
                partner_pia_monthly: 1_000.0,
            }),
            ..Default::default()
        }),
        ..base
    });
    assert_eq!(couple_ss.fi_waterfall.annual_guaranteed_income, 62_640.0);
    assert!(couple_ss.success_rate_pct > claim_70.success_rate_pct);
}

#[test]
fn adopted_spia_funding_order_cola_and_guardrails_integration() {
    let base = MonteCarloInput {
        current_invested_assets: 1_000_000.0,
        retirement_pre_tax_assets: Some(500_000.0),
        taxable_invested_assets: Some(300_000.0),
        retirement_roth_assets: Some(200_000.0),
        current_age: 65.0,
        target_retirement_age: 65.0,
        life_expectancy_age: 95.0,
        monthly_savings_contribution: 0.0,
        annual_retirement_spend: 55_000.0,
        social_security_monthly_est: 0.0,
        social_security_start_age: 67.0,
        safe_withdrawal_rate_pct: 4.5,
        effective_retirement_tax_rate_pct: Some(22.0),
        return_model: Some(ReturnModelMode::BlockBootstrap),
        withdrawal_strategy: Some(WithdrawalStrategyMode::Guardrails),
        portfolio_weights: Some(HistoricalPortfolioWeights {
            equity_weight: 0.7,
            bond_weight: 0.3,
            cash_weight: 0.0,
            intl_equity_share: Some(0.3),
            ..Default::default()
        }),
        simulations: Some(400),
        seed: Some(20_261_225),
        skip_sensitivity: true,
        ..Default::default()
    };

    let no_spia = run_monte_carlo_retirement(&base);
    assert!(no_spia.spia_summary.is_none());

    let spia_trad = run_monte_carlo_retirement(&MonteCarloInput {
        adopted_strategies: Some(AdoptedStrategies {
            spia: Some(AdoptedSpiaStrategy {
                enabled: true,
                purchase_age: 65,
                annuity_share: 0.40,
                survivor_pct: 0.0,
                cola_mode: ColaMode::RealCpi,
                period_certain_years: 0,
                insurer_load: 0.05,
                funding_order: FundingOrder::Optimal,
                primary_sex: Some(Sex::Unisex),
                partner_sex: None,
                primary_health_multiplier: Some(1.0),
                partner_health_multiplier: None,
            }),
            ..Default::default()
        }),
        ..base.clone()
    });

    let sum_trad = spia_trad.spia_summary.expect("spia summary populated");
    assert_eq!(sum_trad.executed_purchase_age, 65);
    assert_eq!(sum_trad.funded_traditional, 400_000.0);
    assert_eq!(sum_trad.funded_taxable, 0.0);
    assert_eq!(sum_trad.funded_roth, 0.0);
    assert_eq!(sum_trad.upfront_tax_paid, 0.0);
    assert_eq!(sum_trad.premium_paid, 400_000.0);
    // At age 65 unisex real CPI 5% load, payout rate ~5.3% -> ~$21k/yr real guaranteed income
    assert!(sum_trad.initial_annual_real_income > 18_000.0);
    assert!(sum_trad.initial_annual_real_income < 26_000.0);

    // SPIA guaranteed floor preserves or lifts Guyton-Klinger P10 floor & cuts guardrail cuts!
    let gr_no_spia = no_spia.guardrails.expect("baseline guardrails");
    let gr_spia = spia_trad.guardrails.expect("spia guardrails");
    assert!(
        gr_spia.p10_annual_spending_floor >= gr_no_spia.p10_annual_spending_floor,
        "SPIA floor should preserve or lift P10 spending floor ({} vs {})",
        gr_spia.p10_annual_spending_floor,
        gr_no_spia.p10_annual_spending_floor
    );
    assert!(gr_spia.avg_cut_years < gr_no_spia.avg_cut_years);

    // TaxableFirst pays upfront LTCG tax on $300k taxable (40% gain * 15% LTCG = $18,000 tax)
    let spia_taxable = run_monte_carlo_retirement(&MonteCarloInput {
        adopted_strategies: Some(AdoptedStrategies {
            spia: Some(AdoptedSpiaStrategy {
                enabled: true,
                purchase_age: 65,
                annuity_share: 0.40,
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
            ..Default::default()
        }),
        ..base.clone()
    });
    let sum_tx = spia_taxable
        .spia_summary
        .expect("taxable-first spia summary");
    assert_eq!(sum_tx.funded_taxable, 300_000.0);
    assert_eq!(sum_tx.funded_traditional, 100_000.0);
    assert_eq!(sum_tx.funded_roth, 0.0);
    assert_eq!(sum_tx.upfront_tax_paid, 18_000.0);
    assert_eq!(sum_tx.premium_paid, 382_000.0);
    assert!(sum_tx.initial_annual_real_income < sum_trad.initial_annual_real_income);

    // Couples Joint-and-Survivor 100% yields a lower initial payout rate than single-life
    let spia_joint = run_monte_carlo_retirement(&MonteCarloInput {
        partner_age: Some(63.0),
        adopted_strategies: Some(AdoptedStrategies {
            spia: Some(AdoptedSpiaStrategy {
                enabled: true,
                purchase_age: 65,
                annuity_share: 0.40,
                survivor_pct: 1.0,
                cola_mode: ColaMode::RealCpi,
                period_certain_years: 0,
                insurer_load: 0.05,
                funding_order: FundingOrder::Optimal,
                primary_sex: Some(Sex::Male),
                partner_sex: Some(Sex::Female),
                primary_health_multiplier: Some(1.0),
                partner_health_multiplier: Some(1.0),
            }),
            ..Default::default()
        }),
        ..base.clone()
    });
    let sum_joint = spia_joint.spia_summary.expect("joint spia summary");
    assert!(sum_joint.initial_annual_real_income < sum_trad.initial_annual_real_income);

    // Nominal SPIA starts with a HIGHER initial payout rate than RealCpi (no inflation indexation)
    let spia_nom = run_monte_carlo_retirement(&MonteCarloInput {
        adopted_strategies: Some(AdoptedStrategies {
            spia: Some(AdoptedSpiaStrategy {
                enabled: true,
                purchase_age: 65,
                annuity_share: 0.40,
                survivor_pct: 0.0,
                cola_mode: ColaMode::Nominal,
                period_certain_years: 0,
                insurer_load: 0.05,
                funding_order: FundingOrder::Optimal,
                primary_sex: Some(Sex::Unisex),
                partner_sex: None,
                primary_health_multiplier: Some(1.0),
                partner_health_multiplier: None,
            }),
            ..Default::default()
        }),
        ..base
    });
    let sum_nom = spia_nom.spia_summary.expect("nominal spia summary");
    assert!(sum_nom.initial_annual_real_income > sum_trad.initial_annual_real_income);
}

#[test]
fn adopted_roth_conversion_and_irmaa_cliff_guard() {
    let base = MonteCarloInput {
        current_invested_assets: 1_000_000.0,
        retirement_pre_tax_assets: Some(700_000.0),
        taxable_invested_assets: Some(250_000.0),
        retirement_roth_assets: Some(50_000.0),
        current_age: 60.0,
        target_retirement_age: 60.0,
        life_expectancy_age: 85.0,
        monthly_savings_contribution: 0.0,
        annual_retirement_spend: 45_000.0,
        social_security_monthly_est: 2_500.0,
        social_security_start_age: 70.0,
        effective_retirement_tax_rate_pct: Some(18.0),
        simulations: Some(150),
        seed: Some(9001),
        skip_sensitivity: true,
        ..Default::default()
    };

    let no_conv = run_monte_carlo_retirement(&base);
    assert_eq!(
        no_conv
            .tax_summary
            .expect("tax summary")
            .median_lifetime_roth_converted,
        0.0
    );

    let with_conv_taxable = run_monte_carlo_retirement(&MonteCarloInput {
        adopted_strategies: Some(AdoptedStrategies {
            roth_conversion: Some(AdoptedRothConversionStrategy {
                enabled: true,
                target_bracket_rate_pct: 22.0,
                start_age: 61,
                end_age: 69,
                pay_tax_from_taxable: true,
                avoid_irmaa_cliff: false,
            }),
            ..Default::default()
        }),
        ..base.clone()
    });
    let with_conv_irmaa = run_monte_carlo_retirement(&MonteCarloInput {
        adopted_strategies: Some(AdoptedStrategies {
            roth_conversion: Some(AdoptedRothConversionStrategy {
                enabled: true,
                target_bracket_rate_pct: 22.0,
                start_age: 61,
                end_age: 69,
                pay_tax_from_taxable: true,
                avoid_irmaa_cliff: true,
            }),
            ..Default::default()
        }),
        ..base.clone()
    });
    let with_conv_withheld = run_monte_carlo_retirement(&MonteCarloInput {
        adopted_strategies: Some(AdoptedStrategies {
            roth_conversion: Some(AdoptedRothConversionStrategy {
                enabled: true,
                target_bracket_rate_pct: 22.0,
                start_age: 61,
                end_age: 69,
                pay_tax_from_taxable: false,
                avoid_irmaa_cliff: false,
            }),
            ..Default::default()
        }),
        ..base
    });

    let ts_taxable = with_conv_taxable.tax_summary.expect("conv summary");
    let ts_irmaa = with_conv_irmaa.tax_summary.expect("irmaa-capped summary");
    let ts_withheld = with_conv_withheld.tax_summary.expect("withheld summary");

    assert!(ts_taxable.median_lifetime_roth_converted > 400_000.0);
    assert!(ts_withheld.median_lifetime_roth_converted > 400_000.0);
    // Avoiding the Single IRMAA Tier 1 cliff ($109k vs $121.8k 22% ceiling at age >= 63) caps total converted
    assert!(ts_irmaa.median_lifetime_roth_converted < ts_taxable.median_lifetime_roth_converted);
    assert!(ts_taxable.median_lifetime_federal_tax > 0.0);

    // Verify exact bucket transfer mechanics: paying tax from taxable puts 100% of gross
    // conversion into Roth and lowers Taxable, whereas withholding reduces Roth and spares Taxable.
    let pre_ret_base = MonteCarloInput {
        current_invested_assets: 600_000.0,
        retirement_pre_tax_assets: Some(400_000.0),
        taxable_invested_assets: Some(150_000.0),
        retirement_roth_assets: Some(50_000.0),
        current_age: 57.0,
        target_retirement_age: 60.0,
        life_expectancy_age: 90.0,
        monthly_savings_contribution: 0.0,
        effective_retirement_tax_rate_pct: Some(20.0),
        simulations: Some(100),
        seed: Some(9002),
        skip_sensitivity: true,
        ..Default::default()
    };
    let buckets_pay_taxable = project_pre_retirement_buckets(
        &MonteCarloInput {
            adopted_strategies: Some(AdoptedStrategies {
                roth_conversion: Some(AdoptedRothConversionStrategy {
                    enabled: true,
                    target_bracket_rate_pct: 22.0,
                    start_age: 58,
                    end_age: 60,
                    pay_tax_from_taxable: true,
                    avoid_irmaa_cliff: false,
                }),
                ..Default::default()
            }),
            ..pre_ret_base.clone()
        },
        None,
    );
    let buckets_withheld = project_pre_retirement_buckets(
        &MonteCarloInput {
            adopted_strategies: Some(AdoptedStrategies {
                roth_conversion: Some(AdoptedRothConversionStrategy {
                    enabled: true,
                    target_bracket_rate_pct: 22.0,
                    start_age: 58,
                    end_age: 60,
                    pay_tax_from_taxable: false,
                    avoid_irmaa_cliff: false,
                }),
                ..Default::default()
            }),
            ..pre_ret_base
        },
        None,
    );
    assert!(buckets_pay_taxable.p50.roth > buckets_withheld.p50.roth + 40_000.0);
    assert!(buckets_pay_taxable.p50.taxable + 40_000.0 < buckets_withheld.p50.taxable);
    assert_close(
        "same pre-tax drained",
        buckets_pay_taxable.p50.traditional,
        buckets_withheld.p50.traditional,
        5.0,
    );
}

#[test]
fn deferred_spia_at_future_purchase_age_and_fixed_3pct_cola() {
    let base = MonteCarloInput {
        current_invested_assets: 500_000.0,
        retirement_pre_tax_assets: Some(300_000.0),
        taxable_invested_assets: Some(150_000.0),
        retirement_roth_assets: Some(50_000.0),
        current_age: 50.0,
        target_retirement_age: 65.0,
        life_expectancy_age: 92.0,
        monthly_savings_contribution: 2_500.0,
        annual_retirement_spend: 75_000.0,
        social_security_monthly_est: 2_000.0,
        social_security_start_age: 67.0,
        return_model: Some(ReturnModelMode::BlockBootstrap),
        portfolio_weights: Some(HistoricalPortfolioWeights {
            equity_weight: 0.7,
            bond_weight: 0.3,
            cash_weight: 0.0,
            intl_equity_share: Some(0.3),
            ..Default::default()
        }),
        simulations: Some(150),
        seed: Some(20_261_230),
        skip_sensitivity: true,
        ..Default::default()
    };

    let res = run_monte_carlo_retirement(&MonteCarloInput {
        adopted_strategies: Some(AdoptedStrategies {
            spia: Some(AdoptedSpiaStrategy {
                enabled: true,
                purchase_age: 65,
                annuity_share: 0.30,
                survivor_pct: 0.0,
                cola_mode: ColaMode::Fixed3Pct,
                period_certain_years: 10,
                insurer_load: 0.05,
                funding_order: FundingOrder::TradFirst,
                primary_sex: Some(Sex::Female),
                partner_sex: None,
                primary_health_multiplier: Some(1.0),
                partner_health_multiplier: None,
            }),
            ..Default::default()
        }),
        ..base
    });

    let buckets_at_65 = res
        .projected_buckets_at_retirement
        .expect("buckets captured before age-65 SPIA");
    let spia_sum = res.spia_summary.expect("deferred SPIA executed at age 65");
    assert_eq!(spia_sum.executed_purchase_age, 65);
    // 30% of median age-65 portfolio (~$1.5M+) -> premium_paid ~30% of p50 total
    assert!(spia_sum.premium_paid > 0.25 * buckets_at_65.p50.total());
    assert!(spia_sum.premium_paid < 0.35 * buckets_at_65.p50.total());
    assert!(spia_sum.initial_annual_real_income > 0.0);
}

// ===========================================================================
// 7. Pluggable AnnualTaxSolver Hook & Progressive Bucket Preservation
// ===========================================================================

struct MockProgressiveTaxSolver {
    calls: AtomicUsize,
}

impl AnnualTaxSolver for MockProgressiveTaxSolver {
    fn solve_year(&self, req: &AnnualTaxYearRequest<'_>) -> AnnualTaxYearOutcome {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let mut t = req.balances.taxable;
        let mut pt = req.balances.traditional;
        let mut rt = req.balances.roth;

        let rmd = if req.tax_config.include_rmd && req.primary_age >= 75 && pt > 0.0 {
            let amt = pt / 24.6;
            pt -= amt;
            amt
        } else {
            0.0
        };

        let gross_inflow =
            req.social_security_gross + req.ordinary_income_gross + req.tax_free_income + rmd;
        let fed_tax = (req.ordinary_income_gross + rmd) * 0.22;
        let state_tax = (req.ordinary_income_gross + rmd) * req.tax_config.state_tax_rate;
        let hit_irmaa = req.tax_config.include_irmaa && gross_inflow > 109_000.0;
        let irmaa = if hit_irmaa { 1_200.0 } else { 0.0 };

        let net_need = req.target_after_tax_spend + fed_tax + state_tax + irmaa
            - gross_inflow
            - req.life_event_delta;
        if net_need > 0.0 {
            let from_t = t.min(net_need);
            t -= from_t;
            let rem = net_need - from_t;
            let from_pt = pt.min(rem);
            pt -= from_pt;
            let rem2 = rem - from_pt;
            rt = (rt - rem2).max(0.0);
        } else {
            t += -net_need;
        }

        AnnualTaxYearOutcome {
            balances: AccountBalances {
                traditional: pt.max(0.0),
                taxable: t.max(0.0),
                roth: rt.max(0.0),
            },
            federal_tax: fed_tax,
            state_tax,
            irmaa,
            marginal_rate: 0.22,
            gross_income: gross_inflow,
            magi: gross_inflow,
            rmd_taken: rmd,
            roth_converted: 0.0,
            hit_irmaa,
        }
    }
}

#[test]
fn pluggable_annual_tax_solver_and_progressive_bucket_preservation() {
    let input = MonteCarloInput {
        current_invested_assets: 1_000_000.0,
        retirement_pre_tax_assets: Some(600_000.0),
        taxable_invested_assets: Some(250_000.0),
        retirement_roth_assets: Some(150_000.0),
        effective_retirement_tax_rate_pct: Some(0.0),
        current_age: 70.0,
        target_retirement_age: 70.0,
        life_expectancy_age: 85.0,
        monthly_savings_contribution: 0.0,
        annual_retirement_spend: 65_000.0,
        social_security_monthly_est: 3_000.0,
        social_security_start_age: 70.0,
        annual_pension_or_other_income: Some(80_000.0),
        tax_config: Some(TaxConfig {
            filing_status: FilingStatus::Single,
            regime_mode: TaxRegimeMode::Progressive,
            state_tax_rate: 0.05,
            include_rmd: true,
            include_irmaa: true,
            ..Default::default()
        }),
        simulations: Some(60),
        seed: Some(1234),
        skip_sensitivity: true,
        ..Default::default()
    };

    // Progressive mode MUST NOT collapse 3 buckets when effective_retirement_tax_rate_pct == 0!
    let flat_collapsed = resolve_initial_tax_buckets(&input, 0.0, false);
    assert_eq!(flat_collapsed.traditional, 0.0);
    assert_eq!(flat_collapsed.taxable, 1_000_000.0);

    let prog_preserved = resolve_initial_tax_buckets(&input, 0.0, true);
    assert_eq!(prog_preserved.traditional, 600_000.0);
    assert_eq!(prog_preserved.taxable, 250_000.0);
    assert_eq!(prog_preserved.roth, 150_000.0);

    let solver = MockProgressiveTaxSolver {
        calls: AtomicUsize::new(0),
    };
    let res = run_monte_carlo_retirement_with_solver(&input, &solver);
    assert_eq!(res.tax_mode, TaxRegimeMode::Progressive);
    assert_eq!(solver.calls.load(Ordering::Relaxed), 60 * 15);

    let ts = res.tax_summary.expect("progressive tax summary");
    assert!(ts.median_lifetime_federal_tax > 0.0);
    assert!(ts.median_lifetime_state_tax > 0.0);
    assert!(ts.median_lifetime_irmaa > 0.0);
    assert!(ts.median_lifetime_rmd_total > 0.0);
    assert_eq!(ts.median_peak_marginal_rate_pct, 22.0);
    assert_eq!(ts.pct_paths_hit_irmaa, 100.0);
}

// ===========================================================================
// 8. CamelCase JSON Wire Contract Round-Trip
// ===========================================================================

#[test]
fn camel_case_json_wire_contract_deserializes_and_serializes_cleanly() {
    let raw_json = r#"{
        "currentInvestedAssets": 400000,
        "currentAge": 35,
        "targetRetirementAge": 60,
        "lifeExpectancyAge": 90,
        "monthlySavingsContribution": 3000,
        "annualRetirementSpend": 80000,
        "socialSecurityMonthlyEst": 2000,
        "socialSecurityStartAge": 67,
        "expectedRealReturnPct": 5.5,
        "returnVolatilityPct": 12.0,
        "safeWithdrawalRatePct": 4.0,
        "returnModel": "block_bootstrap",
        "withdrawalStrategy": "guardrails",
        "simulations": 80,
        "seed": 42,
        "skipSensitivity": true,
        "currentYear": 2026
    }"#;

    let parsed: MonteCarloInput =
        serde_json::from_str(raw_json).expect("camelCase JSON must deserialize");
    let res = run_monte_carlo_retirement(&parsed);
    let out_val = serde_json::to_value(&res).expect("result must serialize to JSON");
    let obj = out_val.as_object().expect("root is object");

    for key in [
        "grossFiNumber",
        "fiNumber",
        "fiWaterfall",
        "leanFiNumber",
        "fatFiNumber",
        "fiProgressPct",
        "grossFiProgressPct",
        "afterTaxInvestedAssets",
        "afterTaxFiProgressPct",
        "coastFiNumber",
        "isCoastFiReached",
        "successRatePct",
        "medianAtRetirement",
        "medianAtEnd",
        "p10AtEnd",
        "p90AtEnd",
        "series",
        "returnModel",
        "historicalDataSpan",
        "withdrawalStrategy",
        "guardrails",
        "taxMode",
        "taxSummary",
        "projectedBucketsAtRetirement",
    ] {
        assert!(
            obj.contains_key(key),
            "missing camelCase output key `{key}`"
        );
    }
    assert_eq!(obj["returnModel"], "block_bootstrap");
    assert_eq!(obj["withdrawalStrategy"], "guardrails");
    assert_eq!(obj["taxMode"], "flat");
}

// ===========================================================================
// 9. Real ProgressiveTaxSolver Integration (RMD, IRMAA, Roth, SPIA+SS+Roth, Speed)
// ===========================================================================

#[test]
fn progressive_tax_mode_rmd_73_vs_75_state_tax_and_tax_hike_stress() {
    let base = MonteCarloInput {
        current_invested_assets: 1_600_000.0,
        retirement_pre_tax_assets: Some(1_200_000.0),
        taxable_invested_assets: Some(300_000.0),
        retirement_roth_assets: Some(100_000.0),
        current_age: 68.0,
        target_retirement_age: 68.0,
        life_expectancy_age: 92.0,
        monthly_savings_contribution: 0.0,
        annual_retirement_spend: 72_000.0,
        social_security_monthly_est: 2_800.0,
        social_security_start_age: 68.0,
        return_model: Some(ReturnModelMode::BlockBootstrap),
        portfolio_weights: Some(HistoricalPortfolioWeights {
            equity_weight: 0.65,
            bond_weight: 0.35,
            cash_weight: 0.0,
            intl_equity_share: Some(0.3),
            ..Default::default()
        }),
        simulations: Some(120),
        seed: Some(20_261_301),
        skip_sensitivity: true,
        ..Default::default()
    };

    // SECURE 2.0 RMD age 73 (born 1958) vs RMD age 75 (born 1962) vs disabled RMD
    let rmd_73 = run_monte_carlo_retirement(&MonteCarloInput {
        tax_config: Some(TaxConfig {
            filing_status: FilingStatus::Single,
            regime_mode: TaxRegimeMode::Progressive,
            primary_birth_year: 1958,
            include_rmd: true,
            include_irmaa: true,
            ..Default::default()
        }),
        ..base.clone()
    });
    let rmd_75 = run_monte_carlo_retirement(&MonteCarloInput {
        tax_config: Some(TaxConfig {
            filing_status: FilingStatus::Single,
            regime_mode: TaxRegimeMode::Progressive,
            primary_birth_year: 1962,
            include_rmd: true,
            include_irmaa: true,
            ..Default::default()
        }),
        ..base.clone()
    });
    let no_rmd = run_monte_carlo_retirement(&MonteCarloInput {
        tax_config: Some(TaxConfig {
            filing_status: FilingStatus::Single,
            regime_mode: TaxRegimeMode::Progressive,
            primary_birth_year: 1962,
            include_rmd: false,
            include_irmaa: true,
            ..Default::default()
        }),
        ..base.clone()
    });

    // Exact SECURE 2.0 age-73 vs age-75 onset: over ages 68..=74, born 1958 takes RMDs at 73 & 74
    // while born 1962 (RMD age 75) has strictly $0 RMDs through age 74.
    let onset_73 = run_monte_carlo_retirement(&MonteCarloInput {
        life_expectancy_age: 74.0,
        tax_config: Some(TaxConfig {
            filing_status: FilingStatus::Single,
            regime_mode: TaxRegimeMode::Progressive,
            primary_birth_year: 1958,
            include_rmd: true,
            include_irmaa: true,
            ..Default::default()
        }),
        ..base.clone()
    });
    let onset_75 = run_monte_carlo_retirement(&MonteCarloInput {
        life_expectancy_age: 74.0,
        tax_config: Some(TaxConfig {
            filing_status: FilingStatus::Single,
            regime_mode: TaxRegimeMode::Progressive,
            primary_birth_year: 1962,
            include_rmd: true,
            include_irmaa: true,
            ..Default::default()
        }),
        ..base.clone()
    });
    assert!(
        onset_73
            .tax_summary
            .expect("onset_73 summary")
            .median_lifetime_rmd_total
            > 50_000.0
    );
    assert_eq!(
        onset_75
            .tax_summary
            .expect("onset_75 summary")
            .median_lifetime_rmd_total,
        0.0
    );

    assert_eq!(rmd_73.tax_mode, TaxRegimeMode::Progressive);
    let ts_73 = rmd_73.tax_summary.expect("rmd_73 summary");
    let ts_75 = rmd_75.tax_summary.expect("rmd_75 summary");
    let ts_no = no_rmd.tax_summary.expect("no_rmd summary");

    assert!(ts_73.median_lifetime_rmd_total > 100_000.0);
    assert!(ts_75.median_lifetime_rmd_total > 100_000.0);
    assert_eq!(ts_no.median_lifetime_rmd_total, 0.0);
    assert!(ts_73.median_lifetime_federal_tax > 0.0);
    assert!(ts_73.median_effective_tax_rate_pct > 0.0);
    assert!(ts_73.median_peak_marginal_rate_pct >= 12.0);

    // State tax + state_taxes_social_security toggle
    let state_no_ss = run_monte_carlo_retirement(&MonteCarloInput {
        tax_config: Some(TaxConfig {
            filing_status: FilingStatus::Single,
            regime_mode: TaxRegimeMode::Progressive,
            state_tax_rate: 0.06,
            state_taxes_social_security: false,
            ..Default::default()
        }),
        ..base.clone()
    });
    let state_with_ss = run_monte_carlo_retirement(&MonteCarloInput {
        tax_config: Some(TaxConfig {
            filing_status: FilingStatus::Single,
            regime_mode: TaxRegimeMode::Progressive,
            state_tax_rate: 0.06,
            state_taxes_social_security: true,
            ..Default::default()
        }),
        ..base.clone()
    });
    let ts_st_no_ss = state_no_ss.tax_summary.expect("state no ss summary");
    let ts_st_ss = state_with_ss.tax_summary.expect("state with ss summary");
    assert!(ts_st_no_ss.median_lifetime_state_tax > 10_000.0);
    assert!(
        ts_st_ss.median_lifetime_state_tax > ts_st_no_ss.median_lifetime_state_tax,
        "taxing SS at state level must strictly increase state tax ({} vs {})",
        ts_st_ss.median_lifetime_state_tax,
        ts_st_no_ss.median_lifetime_state_tax
    );

    // Future tax hike multiplier stress test
    let hiked = run_monte_carlo_retirement(&MonteCarloInput {
        tax_config: Some(TaxConfig {
            filing_status: FilingStatus::Single,
            regime_mode: TaxRegimeMode::Progressive,
            primary_birth_year: 1962,
            tax_hike_multiplier: 1.25,
            ..Default::default()
        }),
        ..base
    });
    let ts_hiked = hiked.tax_summary.expect("hiked tax summary");
    assert!(ts_hiked.median_lifetime_federal_tax > ts_75.median_lifetime_federal_tax);
    assert!(ts_hiked.median_peak_marginal_rate_pct > ts_75.median_peak_marginal_rate_pct);
}

#[test]
fn progressive_irmaa_two_year_lookback_and_roth_cliff_avoidance() {
    // 1. Direct unit check: 2-year lookback MAGI governs current-year IRMAA tier
    let cfg = TaxConfig {
        filing_status: FilingStatus::Single,
        regime_mode: TaxRegimeMode::Progressive,
        include_irmaa: true,
        include_rmd: false,
        ..Default::default()
    };
    let low_lookback = ProgressiveTaxSolver.solve_year(&AnnualTaxYearRequest {
        primary_age: 66,
        partner_age: None,
        balances: AccountBalances {
            traditional: 500_000.0,
            taxable: 100_000.0,
            roth: 50_000.0,
        },
        prior_year_end_traditional: 500_000.0,
        target_after_tax_spend: 50_000.0,
        social_security_gross: 24_000.0,
        ordinary_income_gross: 0.0,
        tax_free_income: 0.0,
        life_event_delta: 0.0,
        is_retired: true,
        roth_conversion: None,
        irmaa_lookback_magi: Some(90_000.0), // below $109k Single Tier 1 cliff
        tax_config: &cfg,
    });
    let high_lookback = ProgressiveTaxSolver.solve_year(&AnnualTaxYearRequest {
        primary_age: 66,
        partner_age: None,
        balances: AccountBalances {
            traditional: 500_000.0,
            taxable: 100_000.0,
            roth: 50_000.0,
        },
        prior_year_end_traditional: 500_000.0,
        target_after_tax_spend: 50_000.0,
        social_security_gross: 24_000.0,
        ordinary_income_gross: 0.0,
        tax_free_income: 0.0,
        life_event_delta: 0.0,
        is_retired: true,
        roth_conversion: None,
        irmaa_lookback_magi: Some(150_000.0), // Tier 2 Single ($2,884.80/yr)
        tax_config: &cfg,
    });
    assert!(!low_lookback.hit_irmaa);
    assert_eq!(low_lookback.irmaa, 0.0);
    assert!(high_lookback.hit_irmaa);
    assert_close("Tier 2 Single IRMAA", high_lookback.irmaa, 2_884.80, 1e-6);

    // 2. Full Monte Carlo: 24% Roth conversions ages 63..=69 trigger IRMAA 2 years later
    //    when avoid_irmaa_cliff = false, and avoid IRMAA cliffs when avoid_irmaa_cliff = true!
    let base = MonteCarloInput {
        current_invested_assets: 1_500_000.0,
        retirement_pre_tax_assets: Some(1_100_000.0),
        taxable_invested_assets: Some(350_000.0),
        retirement_roth_assets: Some(50_000.0),
        current_age: 62.0,
        target_retirement_age: 62.0,
        life_expectancy_age: 74.0,
        monthly_savings_contribution: 0.0,
        annual_retirement_spend: 55_000.0,
        social_security_monthly_est: 2_500.0,
        social_security_start_age: 70.0,
        tax_config: Some(TaxConfig {
            filing_status: FilingStatus::Single,
            regime_mode: TaxRegimeMode::Progressive,
            include_irmaa: true,
            include_rmd: true,
            primary_birth_year: 1964,
            ..Default::default()
        }),
        simulations: Some(100),
        seed: Some(20_261_302),
        skip_sensitivity: true,
        ..Default::default()
    };

    let unguarded = run_monte_carlo_retirement(&MonteCarloInput {
        adopted_strategies: Some(AdoptedStrategies {
            roth_conversion: Some(AdoptedRothConversionStrategy {
                enabled: true,
                target_bracket_rate_pct: 24.0, // ~$218k ceiling -> way over $109k IRMAA cliff
                start_age: 63,
                end_age: 69,
                pay_tax_from_taxable: true,
                avoid_irmaa_cliff: false,
            }),
            ..Default::default()
        }),
        ..base.clone()
    });
    let guarded = run_monte_carlo_retirement(&MonteCarloInput {
        adopted_strategies: Some(AdoptedStrategies {
            roth_conversion: Some(AdoptedRothConversionStrategy {
                enabled: true,
                target_bracket_rate_pct: 24.0,
                start_age: 63,
                end_age: 69,
                pay_tax_from_taxable: true,
                avoid_irmaa_cliff: true,
            }),
            ..Default::default()
        }),
        ..base
    });

    let ts_unguarded = unguarded.tax_summary.expect("unguarded summary");
    let ts_guarded = guarded.tax_summary.expect("guarded summary");

    assert!(ts_unguarded.median_lifetime_irmaa > 10_000.0);
    assert_eq!(ts_unguarded.pct_paths_hit_irmaa, 100.0);
    assert!(
        ts_guarded.median_lifetime_irmaa < ts_unguarded.median_lifetime_irmaa * 0.25,
        "avoid_irmaa_cliff must sharply cut IRMAA ({} vs {})",
        ts_guarded.median_lifetime_irmaa,
        ts_unguarded.median_lifetime_irmaa
    );
    assert!(ts_guarded.median_lifetime_roth_converted > 200_000.0);
    assert!(
        ts_guarded.median_lifetime_roth_converted < ts_unguarded.median_lifetime_roth_converted
    );
}

#[test]
fn progressive_roth_conversion_reduces_rmds_and_lifetime_tax() {
    let base = MonteCarloInput {
        current_invested_assets: 2_400_000.0,
        retirement_pre_tax_assets: Some(1_900_000.0),
        taxable_invested_assets: Some(450_000.0),
        retirement_roth_assets: Some(50_000.0),
        current_age: 60.0,
        target_retirement_age: 60.0,
        life_expectancy_age: 92.0,
        monthly_savings_contribution: 0.0,
        annual_retirement_spend: 75_000.0,
        social_security_monthly_est: 3_000.0,
        social_security_start_age: 70.0,
        return_model: Some(ReturnModelMode::BlockBootstrap),
        portfolio_weights: Some(HistoricalPortfolioWeights {
            equity_weight: 0.65,
            bond_weight: 0.35,
            cash_weight: 0.0,
            intl_equity_share: Some(0.3),
            ..Default::default()
        }),
        tax_config: Some(TaxConfig {
            filing_status: FilingStatus::Single,
            regime_mode: TaxRegimeMode::Progressive,
            primary_birth_year: 1966,
            include_rmd: true,
            include_irmaa: true,
            ..Default::default()
        }),
        simulations: Some(150),
        seed: Some(20_261_303),
        skip_sensitivity: true,
        ..Default::default()
    };

    let baseline = run_monte_carlo_retirement(&base);
    let with_ladder = run_monte_carlo_retirement(&MonteCarloInput {
        adopted_strategies: Some(AdoptedStrategies {
            roth_conversion: Some(AdoptedRothConversionStrategy {
                enabled: true,
                target_bracket_rate_pct: 22.0,
                start_age: 61,
                end_age: 74,
                pay_tax_from_taxable: true,
                avoid_irmaa_cliff: false,
            }),
            ..Default::default()
        }),
        ..base
    });

    let ts_base = baseline.tax_summary.expect("baseline progressive summary");
    let ts_ladder = with_ladder.tax_summary.expect("ladder progressive summary");

    assert!(ts_ladder.median_lifetime_roth_converted > 600_000.0);
    // Converting pre-tax before RMD age 75 slashes forced RMDs and cuts total lifetime tax
    assert!(
        ts_ladder.median_lifetime_rmd_total < ts_base.median_lifetime_rmd_total * 0.60,
        "Roth ladder should slash RMDs ({} vs {})",
        ts_ladder.median_lifetime_rmd_total,
        ts_base.median_lifetime_rmd_total
    );
    assert!(
        ts_ladder.median_total_lifetime_tax < ts_base.median_total_lifetime_tax,
        "22% Roth ladder should reduce median lifetime tax on a large IRA ({} vs {})",
        ts_ladder.median_total_lifetime_tax,
        ts_base.median_total_lifetime_tax
    );
    assert!(ts_ladder.median_peak_marginal_rate_pct <= ts_base.median_peak_marginal_rate_pct);
}

#[test]
fn progressive_combined_adopted_spia_ss_roth_stack() {
    let base = MonteCarloInput {
        current_invested_assets: 1_800_000.0,
        retirement_pre_tax_assets: Some(1_100_000.0),
        taxable_invested_assets: Some(450_000.0),
        retirement_roth_assets: Some(250_000.0),
        current_age: 60.0,
        partner_age: Some(58.0),
        target_retirement_age: 62.0,
        life_expectancy_age: 94.0,
        monthly_savings_contribution: 3_000.0,
        annual_pre_tax_contribution: Some(20_000.0),
        annual_roth_contribution: Some(8_000.0),
        annual_taxable_contribution: Some(8_000.0),
        annual_retirement_spend: 96_000.0,
        social_security_monthly_est: 2_400.0,
        social_security_start_age: 62.0,
        partner_social_security_monthly_est: Some(1_400.0),
        partner_social_security_start_age: Some(62.0),
        safe_withdrawal_rate_pct: 4.5,
        return_model: Some(ReturnModelMode::BlockBootstrap),
        withdrawal_strategy: Some(WithdrawalStrategyMode::Guardrails),
        portfolio_weights: Some(HistoricalPortfolioWeights {
            equity_weight: 0.65,
            bond_weight: 0.35,
            cash_weight: 0.0,
            intl_equity_share: Some(0.3),
            ..Default::default()
        }),
        tax_config: Some(TaxConfig {
            filing_status: FilingStatus::Mfj,
            regime_mode: TaxRegimeMode::Progressive,
            state_tax_rate: 0.05,
            state_taxes_social_security: false,
            include_niit: true,
            include_irmaa: true,
            include_rmd: true,
            embedded_gain_share: 0.45,
            primary_birth_year: 1966,
            partner_birth_year: Some(1968),
            ..Default::default()
        }),
        simulations: Some(200),
        seed: Some(20_261_304),
        skip_sensitivity: true,
        ..Default::default()
    };

    let baseline = run_monte_carlo_retirement(&base);
    let combined = run_monte_carlo_retirement(&MonteCarloInput {
        adopted_strategies: Some(AdoptedStrategies {
            spia: Some(AdoptedSpiaStrategy {
                enabled: true,
                purchase_age: 65,
                annuity_share: 0.25,
                survivor_pct: 0.75,
                cola_mode: ColaMode::RealCpi,
                period_certain_years: 0,
                insurer_load: 0.05,
                funding_order: FundingOrder::Optimal,
                primary_sex: Some(Sex::Male),
                partner_sex: Some(Sex::Female),
                primary_health_multiplier: Some(1.0),
                partner_health_multiplier: Some(1.0),
            }),
            social_security: Some(AdoptedSocialSecurityStrategy {
                enabled: true,
                primary_claim_age: 70,
                partner_claim_age: Some(67),
                primary_pia_monthly: 3_400.0,
                partner_pia_monthly: 2_000.0,
            }),
            roth_conversion: Some(AdoptedRothConversionStrategy {
                enabled: true,
                target_bracket_rate_pct: 22.0,
                start_age: 63,
                end_age: 69,
                pay_tax_from_taxable: true,
                avoid_irmaa_cliff: true,
            }),
            contribution_mix: None,
        }),
        ..base
    });

    assert_eq!(combined.tax_mode, TaxRegimeMode::Progressive);
    let spia_sum = combined.spia_summary.expect("combined SPIA executed");
    assert_eq!(spia_sum.executed_purchase_age, 65);
    assert!(spia_sum.premium_paid > 200_000.0);
    assert!(spia_sum.initial_annual_real_income > 10_000.0);

    let tax_sum = combined.tax_summary.expect("combined tax summary");
    assert!(tax_sum.median_lifetime_roth_converted > 100_000.0);
    assert!(tax_sum.median_lifetime_federal_tax > 0.0);
    assert!(tax_sum.median_lifetime_state_tax > 0.0);
    assert!(tax_sum.median_total_lifetime_tax >= tax_sum.median_lifetime_federal_tax);

    assert!(
        combined.fi_waterfall.annual_guaranteed_income
            > baseline.fi_waterfall.annual_guaranteed_income
    );
    assert!(
        combined.p10_at_end > baseline.p10_at_end,
        "Combined SS+SPIA+Roth stack should lift tough-market ending wealth ({} vs {})",
        combined.p10_at_end,
        baseline.p10_at_end
    );
    assert!(combined.success_rate_pct >= baseline.success_rate_pct);
    assert!(combined.guardrails.is_some());
    assert!(combined.projected_buckets_at_retirement.is_some());
}

#[test]
fn progressive_monte_carlo_1000_sims_performance_budget() {
    let input = MonteCarloInput {
        current_invested_assets: 1_500_000.0,
        retirement_pre_tax_assets: Some(900_000.0),
        taxable_invested_assets: Some(400_000.0),
        retirement_roth_assets: Some(200_000.0),
        current_age: 60.0,
        partner_age: Some(58.0),
        target_retirement_age: 60.0,
        life_expectancy_age: 95.0,
        monthly_savings_contribution: 0.0,
        annual_retirement_spend: 85_000.0,
        social_security_monthly_est: 2_800.0,
        social_security_start_age: 70.0,
        partner_social_security_monthly_est: Some(1_800.0),
        partner_social_security_start_age: Some(67.0),
        return_model: Some(ReturnModelMode::BlockBootstrap),
        withdrawal_strategy: Some(WithdrawalStrategyMode::Guardrails),
        portfolio_weights: Some(HistoricalPortfolioWeights {
            equity_weight: 0.7,
            bond_weight: 0.3,
            cash_weight: 0.0,
            intl_equity_share: Some(0.3),
            ..Default::default()
        }),
        tax_config: Some(TaxConfig {
            filing_status: FilingStatus::Mfj,
            regime_mode: TaxRegimeMode::Progressive,
            state_tax_rate: 0.04,
            include_niit: true,
            include_irmaa: true,
            include_rmd: true,
            ..Default::default()
        }),
        adopted_strategies: Some(AdoptedStrategies {
            spia: Some(AdoptedSpiaStrategy {
                enabled: true,
                purchase_age: 65,
                annuity_share: 0.20,
                survivor_pct: 0.75,
                cola_mode: ColaMode::RealCpi,
                period_certain_years: 0,
                insurer_load: 0.05,
                funding_order: FundingOrder::Optimal,
                primary_sex: Some(Sex::Male),
                partner_sex: Some(Sex::Female),
                primary_health_multiplier: Some(1.0),
                partner_health_multiplier: Some(1.0),
            }),
            social_security: None,
            roth_conversion: Some(AdoptedRothConversionStrategy {
                enabled: true,
                target_bracket_rate_pct: 22.0,
                start_age: 61,
                end_age: 69,
                pay_tax_from_taxable: true,
                avoid_irmaa_cliff: true,
            }),
            contribution_mix: None,
        }),
        simulations: Some(1_000),
        seed: Some(20_261_305),
        skip_sensitivity: true,
        ..Default::default()
    };

    let t0 = Instant::now();
    let res = run_monte_carlo_retirement(&input);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    println!(
        "progressive MC (1,000 sims x 35 yrs w/ guardrails + SPIA + Roth): {elapsed_ms:.2} ms (success={}%, median_tax=${})",
        res.success_rate_pct,
        res.tax_summary.expect("tax summary").median_total_lifetime_tax
    );

    assert_eq!(res.series.len(), 36);
    assert!(res.success_rate_pct > 50.0);
    #[cfg(not(debug_assertions))]
    assert!(
        elapsed_ms < 250.0,
        "release 1,000-sim progressive MC must stay interactive (< 250 ms), took {elapsed_ms:.2} ms"
    );
    #[cfg(debug_assertions)]
    assert!(
        elapsed_ms < 5_000.0,
        "debug 1,000-sim progressive MC unexpectedly slow: {elapsed_ms:.2} ms"
    );
}
