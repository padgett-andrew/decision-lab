//! Study 03 (SPIA Annuities) regression, analytical identity, zero-wealth guard,
//! Couples J&S, and strict Draft 2020-12 SpiaWebBundle contract tests.

use decision_engine::spia::bundle::{build_spia_bundle, SpiaWebBundle};
use decision_engine::spia::couples::{evaluate_spia_couples, CouplesSpiaInput, PartnerSpiaInput};
use decision_engine::spia::lifecycle::{
    evaluate_quick_annuity_dollars, evaluate_quick_annuity_dollars_batch, optimize_annuitization,
};
use decision_engine::spia::presets::{
    build_asset_location_comparison, build_health_sweep, build_puzzle_waterfall, get_preset,
    HEALTH_SWEEP_GRID,
};
use decision_engine::spia::pricing::{price_spia, SpiaParams};
use decision_engine::spia::strategies::evaluate_spia;
use decision_engine::types::{FundingOrder, Sex, StrategyId, SurvivorReductionRule};
use serde_json::Value;

const REGRESSION_JSON: &str = include_str!("fixtures/actuarial_regression.json");
const PARITY_TOL: f64 = 1e-6;
const STRICT_TOL: f64 = 1e-9;

fn load_fixture() -> Value {
    serde_json::from_str(REGRESSION_JSON).expect("actuarial_regression.json must be valid JSON")
}

fn assert_close(label: &str, actual: f64, expected: f64, tol: f64) {
    let diff = (actual - expected).abs();
    let scale = expected.abs().max(1.0);
    assert!(
        diff <= tol * scale,
        "{label}: actual={actual:.12}, expected={expected:.12}, abs_diff={diff:.3e}, rel_tol={tol:.1e}"
    );
}

fn parse_params(v: &Value) -> SpiaParams {
    SpiaParams {
        purchase_age: v["purchase_age"].as_u64().unwrap() as u16,
        sex: serde_json::from_value(v["sex"].clone()).unwrap(),
        traditional_balance: v["traditional_balance"].as_f64().unwrap(),
        taxable_balance: v["taxable_balance"].as_f64().unwrap(),
        roth_balance: v["roth_balance"].as_f64().unwrap(),
        target_annual_spending: v["target_annual_spending"].as_f64().unwrap(),
        ss_annual_real: v["ss_annual_real"].as_f64().unwrap(),
        ss_start_age: v["ss_start_age"].as_u64().unwrap() as u16,
        real_rate: v["real_rate"].as_f64().unwrap(),
        inflation_rate: v["inflation_rate"].as_f64().unwrap(),
        insurer_load: v["insurer_load"].as_f64().unwrap(),
        cola_mode: serde_json::from_value(v["cola_mode"].clone()).unwrap(),
        period_certain_years: v["period_certain_years"].as_u64().unwrap() as u16,
        health_multiplier: v["health_multiplier"].as_f64().unwrap(),
        risk_aversion: v["risk_aversion"].as_f64().unwrap(),
        bequest_strength: v["bequest_strength"].as_f64().unwrap(),
        ltc_shock_prob: v["ltc_shock_prob"].as_f64().unwrap(),
        ltc_shock_cost: v["ltc_shock_cost"].as_f64().unwrap(),
        planning_age: v["planning_age"].as_u64().unwrap() as u16,
        marginal_tax_rate: v["marginal_tax_rate"].as_f64().unwrap(),
        embedded_gain_share: v["embedded_gain_share"].as_f64().unwrap(),
        tax_config: None,
    }
}

#[test]
fn pricing_additive_mwr_identities_and_regression_checkpoints_hold() {
    let fixture = load_fixture();
    for case in fixture["pricing_spot"].as_array().unwrap() {
        let id = case["case_id"].as_str().unwrap();
        let p = parse_params(&case["params"]);
        let pr = price_spia(&p).expect("pricing succeeds");

        // Exact additive MWR bridge: 1.0 + load + adverse_selection + health_edge == mwr_buyer.
        let bridge = pr.mwr_actuarially_fair
            + pr.load_wedge
            + pr.adverse_selection_wedge
            + pr.health_selection_edge;
        assert_close(
            &format!("{id}.mwr_bridge"),
            bridge,
            pr.mwr_buyer,
            STRICT_TOL,
        );

        assert_close(
            &format!("{id}.market_payout_rate"),
            pr.market_payout_rate,
            case["market_payout_rate"].as_f64().unwrap(),
            STRICT_TOL,
        );
        assert_close(
            &format!("{id}.mwr_buyer"),
            pr.mwr_buyer,
            case["mwr_buyer"].as_f64().unwrap(),
            STRICT_TOL,
        );
        assert_close(
            &format!("{id}.after_tax_mwr_buyer"),
            pr.after_tax_mwr_buyer,
            case["after_tax_mwr_buyer"].as_f64().unwrap(),
            STRICT_TOL,
        );
        assert_close(
            &format!("{id}.exclusion_ratio"),
            pr.exclusion_ratio,
            case["exclusion_ratio"].as_f64().unwrap(),
            STRICT_TOL,
        );
        assert_eq!(
            u64::from(pr.basis_recovery_years),
            case["basis_recovery_years"].as_u64().unwrap()
        );
        assert_close(
            &format!("{id}.breakeven_pv_age"),
            pr.breakeven_pv_age,
            case["breakeven_pv_age"].as_f64().unwrap(),
            STRICT_TOL,
        );
    }
}

#[test]
fn lifecycle_optimal_shares_waterfall_and_sweeps_match_regression_and_invariants() {
    let fixture = load_fixture();
    for case in fixture["optimal_spot"].as_array().unwrap() {
        let id = case["case_id"].as_str().unwrap();
        let p = parse_params(&case["params"]);
        let allow_eq = case["allow_liquid_equities"].as_bool().unwrap();
        let b = optimize_annuitization(&p, None, None, true, allow_eq).unwrap();

        assert_close(
            &format!("{id}.opt_share"),
            b.optimal.optimal_annuity_share,
            case["optimal_annuity_share"].as_f64().unwrap(),
            PARITY_TOL,
        );
        assert_close(
            &format!("{id}.aew"),
            b.optimal.aew_optimal,
            case["aew_optimal"].as_f64().unwrap(),
            PARITY_TOL,
        );
        assert_close(
            &format!("{id}.welfare_gain"),
            b.optimal.welfare_gain_dollars,
            case["welfare_gain_dollars"].as_f64().unwrap(),
            PARITY_TOL,
        );
        // Share simplex conservation: annuity + reserve + drawdown == 1.0
        assert_close(
            &format!("{id}.share_sum"),
            b.optimal.optimal_annuity_share
                + b.optimal.optimal_reserve_share
                + b.optimal.optimal_drawdown_share,
            1.0,
            STRICT_TOL,
        );
    }

    // Puzzle waterfall checkpoints
    let wf = build_puzzle_waterfall(None).unwrap();
    let exp_wf = fixture["waterfall"].as_array().unwrap();
    assert_eq!(wf.len(), 7);
    for (act, exp) in wf.iter().zip(exp_wf) {
        assert_eq!(act.step_id, exp["step_id"].as_str().unwrap());
        assert_close(
            &format!("wf.{}.share", act.step_id),
            act.optimal_annuity_share,
            exp["optimal_annuity_share"].as_f64().unwrap(),
            PARITY_TOL,
        );
        assert_close(
            &format!("wf.{}.aew", act.step_id),
            act.aew,
            exp["aew"].as_f64().unwrap(),
            PARITY_TOL,
        );
    }

    // Health sweep monotonicity: higher mortality multiplier -> lower MWR & life expectancy.
    let base = get_preset("healthy_retiree_65").unwrap().parameters;
    let sw = build_health_sweep(&base, &HEALTH_SWEEP_GRID, None).unwrap();
    assert!(sw.mwr_buyer.windows(2).all(|w| w[1] < w[0]));
    assert!(sw.life_expectancy.windows(2).all(|w| w[1] < w[0]));

    // Asset location ordering: Traditional IRA triggers $0 upfront tax vs Taxable upfront LTCG.
    let alc = build_asset_location_comparison(&base, "healthy_retiree_65", None).unwrap();
    assert_eq!(alc.accounts.len(), 3);
    assert_eq!(alc.accounts[0].upfront_tax_rate, 0.0);
    assert!(alc.accounts[1].upfront_tax_rate > 0.0);
    assert_eq!(alc.accounts[2].upfront_tax_rate, 0.0);
}

#[test]
fn wasm_evaluate_spia_zero_wealth_guard_extra_fields_and_batch_sparklines() {
    let zero_p = SpiaParams {
        traditional_balance: 0.0,
        taxable_balance: 0.0,
        roth_balance: 0.0,
        purchase_age: 65,
        ss_start_age: 65,
        ss_annual_real: 28_000.0,
        ..SpiaParams::default()
    };
    let eval_zero = evaluate_spia(&zero_p, None, true).expect("$0 wealth must not error");
    assert_eq!(eval_zero.total_wealth, 0.0);
    assert_eq!(eval_zero.optimal.optimal_annuity_share, 0.0);
    assert_eq!(eval_zero.optimal.liquid_equity_weight, 0.6);
    assert_eq!(eval_zero.optimal.aew_optimal, 1.0);
    assert_eq!(
        eval_zero.optimal.initial_after_tax_guaranteed_income,
        28_000.0
    );
    assert!(eval_zero.strategies.is_empty());
    assert!(eval_zero.early_bridge.is_none());
    assert_eq!(evaluate_quick_annuity_dollars(&zero_p, None).unwrap(), 0.0);

    let base = get_preset("healthy_retiree_65").unwrap().parameters;
    let fast = evaluate_spia(&base, None, false).unwrap();
    assert!(fast.strategies.is_empty());
    assert_eq!(fast.optimal.aew_full_spia, fast.optimal.aew_optimal);
    assert!(fast.pricing.after_tax_mwr_general_pop > 0.7);
    assert!(fast.pricing.after_tax_breakeven_pv_age.is_some());
    assert_close(
        "taxable_upfront_rate",
        fast.pricing.taxable_upfront_rate,
        0.06,
        STRICT_TOL,
    );
    assert_close(
        "bucket_conservation",
        fast.optimal.annuity_traditional_dollars
            + fast.optimal.annuity_taxable_dollars
            + fast.optimal.annuity_roth_dollars
            + fast.optimal.liquid_traditional_dollars
            + fast.optimal.liquid_taxable_dollars
            + fast.optimal.liquid_roth_dollars,
        base.total_wealth(),
        STRICT_TOL,
    );

    let full = evaluate_spia(&base, None, true).unwrap();
    assert_eq!(full.strategies.len(), 5);
    assert_eq!(full.strategies[0].strategy_id, StrategyId::Equities100);
    assert_eq!(full.strategies[4].strategy_id, StrategyId::FullSpia);

    let sweep_params: Vec<SpiaParams> = [0.5, 0.72, 1.0, 1.5]
        .into_iter()
        .map(|h| SpiaParams {
            health_multiplier: h,
            ..base.clone()
        })
        .collect();
    let batch = evaluate_quick_annuity_dollars_batch(&sweep_params, None).unwrap();
    for (p, b_val) in sweep_params.iter().zip(&batch) {
        assert_eq!(*b_val, evaluate_quick_annuity_dollars(p, None).unwrap());
    }
    assert!(batch[0] > 0.0);
    assert_eq!(batch[3], 0.0);
}

#[test]
fn couples_joint_and_survivor_spia_and_single_fallback() {
    let base = get_preset("healthy_retiree_65").unwrap().parameters;
    let solo = evaluate_spia_couples(
        &CouplesSpiaInput {
            primary: base.clone(),
            partner: None,
            funding_order: FundingOrder::Optimal,
            override_annuity_share: None,
        },
        None,
    )
    .unwrap();
    let direct = evaluate_spia(&base, None, false).unwrap();
    assert!(!solo.is_joint);
    assert_eq!(solo.survivor_pct, 0.0);
    assert_close(
        "solo.payout",
        solo.pricing.market_payout_rate,
        direct.pricing.market_payout_rate,
        STRICT_TOL,
    );
    assert_close(
        "solo.opt_share",
        solo.optimal.optimal_annuity_share,
        direct.optimal.optimal_annuity_share,
        PARITY_TOL,
    );

    let run_js = |surv: f64, order: FundingOrder| {
        evaluate_spia_couples(
            &CouplesSpiaInput {
                primary: SpiaParams {
                    sex: Sex::Male,
                    health_multiplier: 0.85,
                    ..base.clone()
                },
                partner: Some(PartnerSpiaInput {
                    age: 63,
                    sex: Sex::Female,
                    health_multiplier: 0.75,
                    ss_annual_real: 22_000.0,
                    ss_start_age: 67,
                    survivor_pct: surv,
                    reduction_rule: SurvivorReductionRule::EitherDeath,
                }),
                funding_order: order,
                override_annuity_share: Some(0.30),
            },
            None,
        )
        .unwrap()
    };
    let js_50 = run_js(0.50, FundingOrder::Optimal);
    let js_75 = run_js(0.75, FundingOrder::Optimal);
    let js_100 = run_js(1.00, FundingOrder::Optimal);
    let js_100_tax_first = run_js(1.00, FundingOrder::TaxableFirst);

    assert!(js_50.is_joint && js_75.is_joint && js_100.is_joint);
    assert!(direct.pricing.market_payout_rate > js_50.pricing.market_payout_rate);
    assert!(js_50.pricing.market_payout_rate > js_75.pricing.market_payout_rate);
    assert!(js_75.pricing.market_payout_rate > js_100.pricing.market_payout_rate);
    assert_eq!(js_100.selected.upfront_tax_cost_dollars, 0.0);
    assert!(js_100_tax_first.selected.upfront_tax_cost_dollars > 5_000.0);

    for res in [&js_50, &js_75, &js_100] {
        let p = &res.pricing;
        let recon = p.mwr_actuarially_fair
            + p.load_wedge
            + p.adverse_selection_wedge
            + p.health_selection_edge;
        assert_close("js.mwr_bridge", recon, p.mwr_buyer, STRICT_TOL);
        assert_close(
            "js.selected_share",
            res.selected.annuity_share,
            0.30,
            STRICT_TOL,
        );
        assert!(res.income_floor_series.len() >= 31);
    }
}

#[test]
fn spia_web_bundle_satisfies_size_headroom_calibration_and_strict_schema() {
    let bundle = build_spia_bundle("2026-01-01T00:00:00Z").expect("bundle builds cleanly");
    let compact = serde_json::to_string(&bundle).unwrap();
    // Enforce >= 2 KB headroom under 76 KB ceiling (relieving the 559 B pinch).
    assert!(
        compact.len() <= 76 * 1024 - 2048,
        "bundle JSON must stay <= 75,776 bytes (>= 2 KB headroom under 76 KB), got {} bytes",
        compact.len()
    );
    let actual_val: Value = serde_json::from_str(&compact).unwrap();

    assert_eq!(bundle.presets.len(), 7);
    assert_eq!(bundle.puzzle_waterfall.len(), 7);
    assert_eq!(bundle.social_security_bridge.claiming_options.len(), 3);
    assert_eq!(bundle.asset_location_comparison.accounts.len(), 3);
    assert_eq!(bundle.product_landscape.products.len(), 6);
    assert!(bundle.meta.citations.len() >= 35);

    let val = &bundle.validation;
    assert_eq!(val.simulation_config.n_draws, 2_000);
    assert_eq!(val.strategy_outcomes.len(), 5);
    assert!(val.survival_calibration[0].brier_score < val.survival_calibration[1].brier_score);
    assert!(val.survival_calibration[1].brier_score < val.survival_calibration[2].brier_score);
    assert!(val.survival_calibration[0].log_loss < val.survival_calibration[1].log_loss);
    assert!(val.shortfall_calibration[0].brier_score < val.shortfall_calibration[1].brier_score);
    assert!(val.shortfall_calibration[0].brier_score < val.shortfall_calibration[2].brier_score);

    let mut bad_extra = actual_val.clone();
    bad_extra["unknown_root_key"] = Value::Bool(true);
    assert!(serde_json::from_value::<SpiaWebBundle>(bad_extra).is_err());
    let mut bad_ver = actual_val.clone();
    bad_ver["meta"]["schema_version"] = Value::String("2.0.0".to_string());
    assert!(serde_json::from_value::<SpiaWebBundle>(bad_ver).is_err());

    #[cfg(feature = "schema")]
    {
        let schema = decision_engine::spia::spia_bundle_schema_value().unwrap();
        assert_eq!(
            schema["$schema"].as_str(),
            Some("https://json-schema.org/draft/2020-12/schema")
        );
        assert_eq!(
            schema["$id"].as_str(),
            Some("https://apadgett.com/schemas/decision-lab/spia-annuities.v1.schema.json")
        );
        assert_eq!(schema["x-schema-version"].as_str(), Some("1.0.0"));
        assert_eq!(schema["x-study-slug"].as_str(), Some("spia_annuities"));
        assert_eq!(schema["additionalProperties"].as_bool(), Some(false));
    }
}
