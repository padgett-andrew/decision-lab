//! Comprehensive golden-regression parity tests (< 1e-6) against Python `spia_annuities`
//! (`tests/fixtures/spia_golden.json`), plus WASM zero-wealth guard, Couples J&S, and
//! Draft 2020-12 SpiaWebBundle schema contract tests.

use decision_engine::mortality::default_mortality_anchors;
use decision_engine::spia::bridge::{evaluate_early_retirement_bridge, evaluate_study_ss_bridge};
use decision_engine::spia::bundle::{build_spia_bundle, SpiaWebBundle};
use decision_engine::spia::couples::{evaluate_spia_couples, CouplesSpiaInput, PartnerSpiaInput};
use decision_engine::spia::lifecycle::{
    best_reserve_for_alpha, evaluate_allocation, evaluate_quick_annuity_dollars,
    evaluate_quick_annuity_dollars_batch, optimize_annuitization, solve_aew,
};
use decision_engine::spia::presets::{
    build_asset_location_comparison, build_health_sweep, build_puzzle_waterfall, get_preset,
    HEALTH_SWEEP_GRID,
};
use decision_engine::spia::pricing::{price_spia, real_payout_path_per_dollar, SpiaParams};
use decision_engine::spia::strategies::{evaluate_spia, evaluate_strategies_with_trajectory};
use decision_engine::spia::tax_location::{
    build_funding_split, build_portfolio_tax_context, compute_exclusion_ratio,
    evaluate_spia_tax_profile, liquid_profile_for_balances, ltcg_tax_rate,
    merton_after_tax_ce_return, optimal_liquid_equity_weight, portfolio_tax_drag,
    SpiaContractTaxInput, TaxAccountSpec,
};
use decision_engine::spia::utility::{build_lifecycle_context, crra_utility, spending_utility};
use decision_engine::types::{
    AccountBalances, AccountType, ColaMode, FundingOrder, MortalityBasis, Sex, StrategyId,
    SurvivorReductionRule,
};
use serde_json::Value;

const GOLDEN_JSON: &str = include_str!("fixtures/spia_golden.json");
const PARITY_TOL: f64 = 1e-6;
const STRICT_TOL: f64 = 1e-9;

fn load_golden() -> Value {
    serde_json::from_str(GOLDEN_JSON).expect("spia_golden.json must be valid JSON")
}

fn assert_close(label: &str, actual: f64, expected: f64, tol: f64) {
    let diff = (actual - expected).abs();
    let scale = expected.abs().max(1.0);
    assert!(
        diff <= tol * scale,
        "{label}: actual={actual:.12}, expected={expected:.12}, abs_diff={diff:.3e}, rel_tol={tol:.1e}"
    );
}

fn parse_sex(v: &Value) -> Sex {
    serde_json::from_value(v.clone()).expect("valid Sex")
}

fn parse_cola(v: &Value) -> ColaMode {
    serde_json::from_value(v.clone()).expect("valid ColaMode")
}

fn parse_acct(v: &Value) -> AccountType {
    serde_json::from_value(v.clone()).expect("valid AccountType")
}

fn parse_py_params(v: &Value) -> SpiaParams {
    SpiaParams {
        purchase_age: v["purchase_age"].as_u64().unwrap() as u16,
        sex: parse_sex(&v["sex"]),
        traditional_balance: v["traditional_balance"].as_f64().unwrap(),
        taxable_balance: v["taxable_balance"].as_f64().unwrap(),
        roth_balance: v["roth_balance"].as_f64().unwrap(),
        target_annual_spending: v["target_annual_spending"].as_f64().unwrap(),
        ss_annual_real: v["ss_annual_real"].as_f64().unwrap(),
        ss_start_age: v["ss_start_age"].as_u64().unwrap() as u16,
        real_rate: v["real_rate"].as_f64().unwrap(),
        inflation_rate: v["inflation_rate"].as_f64().unwrap(),
        insurer_load: v["insurer_load"].as_f64().unwrap(),
        cola_mode: parse_cola(&v["cola_mode"]),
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
fn golden_pricing_mwr_and_exclusion_ratio_match_python_to_1e_9() {
    let golden = load_golden();
    let cases = golden["pricing_cases"]["cases"].as_array().unwrap();
    assert!(cases.len() >= 15);
    for c in cases {
        let id = c["case_id"].as_str().unwrap();
        let p = parse_py_params(&c["params"]);
        let actual = price_spia(&p).expect("pricing should succeed");
        let exp = &c["pricing"];

        for (field, a) in [
            (
                "fair_payout_rate_general_pop",
                actual.fair_payout_rate_general_pop,
            ),
            (
                "fair_payout_rate_annuitant",
                actual.fair_payout_rate_annuitant,
            ),
            ("market_payout_rate", actual.market_payout_rate),
            (
                "annual_initial_income_per_100k",
                actual.annual_initial_income_per_100k,
            ),
            ("tips_ladder_payout_rate", actual.tips_ladder_payout_rate),
            (
                "mortality_credit_rate_boost",
                actual.mortality_credit_rate_boost,
            ),
            (
                "mortality_credit_annual_dollars",
                actual.mortality_credit_annual_dollars,
            ),
            ("mwr_actuarially_fair", actual.mwr_actuarially_fair),
            ("mwr_annuitant", actual.mwr_annuitant),
            ("mwr_general_pop", actual.mwr_general_pop),
            ("mwr_buyer", actual.mwr_buyer),
            ("load_wedge", actual.load_wedge),
            ("adverse_selection_wedge", actual.adverse_selection_wedge),
            ("health_selection_edge", actual.health_selection_edge),
            ("breakeven_real_age", actual.breakeven_real_age),
            ("breakeven_pv_age", actual.breakeven_pv_age),
            ("prob_beat_breakeven_pv", actual.prob_beat_breakeven_pv),
            ("life_expectancy_buyer", actual.life_expectancy_buyer),
            (
                "life_expectancy_general_pop",
                actual.life_expectancy_general_pop,
            ),
            (
                "life_expectancy_annuitant",
                actual.life_expectancy_annuitant,
            ),
            ("prob_survive_85", actual.prob_survive_85),
            ("prob_survive_90", actual.prob_survive_90),
            ("prob_survive_95", actual.prob_survive_95),
            ("after_tax_mwr_buyer", actual.after_tax_mwr_buyer),
            ("exclusion_ratio", actual.exclusion_ratio),
            ("upfront_tax_rate", actual.upfront_tax_rate),
            ("ltcg_rate", actual.ltcg_rate),
        ] {
            assert_close(
                &format!("{id}.{field}"),
                a,
                exp[field].as_f64().unwrap(),
                STRICT_TOL,
            );
        }
        assert_eq!(
            actual.basis_recovery_years as u64,
            exp["basis_recovery_years"].as_u64().unwrap(),
            "{id}.basis_recovery_years"
        );
        assert_eq!(
            actual.tax_summary_note,
            exp["tax_summary_note"].as_str().unwrap(),
            "{id}.tax_summary_note"
        );
        let (excl_raw, rec_raw) =
            compute_exclusion_ratio(actual.market_payout_rate, actual.life_expectancy_annuitant);
        assert_close(
            &format!("{id}.exclusion_ratio_raw"),
            excl_raw,
            c["exclusion_ratio_raw"].as_f64().unwrap(),
            STRICT_TOL,
        );
        assert_eq!(
            rec_raw as u64,
            c["basis_recovery_years_raw"].as_u64().unwrap()
        );
    }
}

#[test]
fn golden_tax_and_asset_location_match_python_to_1e_9() {
    let golden = load_golden();
    let tc = &golden["tax_cases"];

    for row in tc["ltcg_map"].as_array().unwrap() {
        let mtr = row["marginal_tax_rate"].as_f64().unwrap();
        assert_close(
            "ltcg_rate",
            ltcg_tax_rate(mtr),
            row["ltcg_rate"].as_f64().unwrap(),
            STRICT_TOL,
        );
    }
    for row in tc["equity_weights"].as_array().unwrap() {
        let g = row["risk_aversion"].as_f64().unwrap();
        assert_close(
            "liquid_equity_weight",
            optimal_liquid_equity_weight(g),
            row["liquid_equity_weight"].as_f64().unwrap(),
            STRICT_TOL,
        );
    }
    for row in tc["tax_drags"].as_array().unwrap() {
        let acct = parse_acct(&row["account_type"]);
        let w = row["equity_weight"].as_f64().unwrap();
        let r = row["real_rate"].as_f64().unwrap();
        let mtr = row["marginal_tax_rate"].as_f64().unwrap();
        let drag = portfolio_tax_drag(acct, w, r, mtr);
        let ce = merton_after_tax_ce_return(r, 3.0, w * 0.045, w * 0.16, drag);
        assert_close("drag", drag, row["drag"].as_f64().unwrap(), STRICT_TOL);
        assert_close(
            "ce_return",
            ce,
            row["ce_return"].as_f64().unwrap(),
            STRICT_TOL,
        );
    }

    let baseline = get_preset("healthy_retiree_65").unwrap().parameters;
    let pr = price_spia(&baseline).unwrap();
    let c_buyer = decision_engine::mortality::survival_curve(
        baseline.purchase_age,
        baseline.sex,
        MortalityBasis::GeneralPop,
        baseline.health_multiplier,
    )
    .unwrap();
    let unit_spia = real_payout_path_per_dollar(
        c_buyer.mid_year_survival.len(),
        pr.market_payout_rate,
        baseline.cola_mode,
        baseline.inflation_rate,
    );
    let contract = SpiaContractTaxInput::from_single_curve(
        baseline.real_rate,
        baseline.risk_aversion,
        pr.market_payout_rate,
        pr.life_expectancy_annuitant,
        baseline.period_certain_years,
        &c_buyer,
        &unit_spia,
    );
    let ctx = build_portfolio_tax_context(
        baseline.balances(),
        baseline.marginal_tax_rate,
        baseline.embedded_gain_share,
        &contract,
        true,
    );
    let exp_ctx = &tc["baseline_portfolio_tax_context"];
    assert_close(
        "mwr_trad",
        ctx.mwr_after_tax_trad,
        exp_ctx["mwr_after_tax_trad"].as_f64().unwrap(),
        STRICT_TOL,
    );
    assert_close(
        "mwr_tax",
        ctx.mwr_after_tax_taxable,
        exp_ctx["mwr_after_tax_taxable"].as_f64().unwrap(),
        STRICT_TOL,
    );
    assert_close(
        "mwr_roth",
        ctx.mwr_after_tax_roth,
        exp_ctx["mwr_after_tax_roth"].as_f64().unwrap(),
        STRICT_TOL,
    );

    for row in tc["funding_splits"].as_array().unwrap() {
        let amt = row["annuity_dollars"].as_f64().unwrap();
        let sp = build_funding_split(&ctx, amt);
        let rem = AccountBalances {
            traditional: sp.liquid_traditional,
            taxable: sp.liquid_taxable,
            roth: sp.liquid_roth,
        };
        let liq = liquid_profile_for_balances(&ctx, rem);
        assert_close(
            "split.trad",
            sp.traditional,
            row["split"]["traditional"].as_f64().unwrap(),
            STRICT_TOL,
        );
        assert_close(
            "split.taxable",
            sp.taxable,
            row["split"]["taxable"].as_f64().unwrap(),
            STRICT_TOL,
        );
        assert_close(
            "split.roth",
            sp.roth,
            row["split"]["roth"].as_f64().unwrap(),
            STRICT_TOL,
        );
        assert_close(
            "split.upfront",
            sp.upfront_tax_dollars,
            row["split"]["upfront_tax_dollars"].as_f64().unwrap(),
            STRICT_TOL,
        );
        assert_close(
            "split.eff_mwr",
            sp.effective_after_tax_mwr,
            row["split"]["effective_after_tax_mwr"].as_f64().unwrap(),
            STRICT_TOL,
        );
        assert_close(
            "liq.ce",
            liq.liquid_ce_real_return,
            row["remaining_liquid_profile"]["liquid_ce_real_return"]
                .as_f64()
                .unwrap(),
            STRICT_TOL,
        );
    }

    for row in tc["single_account_profiles"].as_array().unwrap() {
        let acct = parse_acct(&row["account_type"]);
        let prof = evaluate_spia_tax_profile(
            TaxAccountSpec {
                account_type: acct,
                marginal_tax_rate: baseline.marginal_tax_rate,
                embedded_gain_share: baseline.embedded_gain_share,
            },
            &contract,
            true,
        );
        assert_close(
            "prof.mwr",
            prof.after_tax_mwr_buyer,
            row["after_tax_mwr_buyer"].as_f64().unwrap(),
            STRICT_TOL,
        );
        assert_close(
            "prof.excl",
            prof.exclusion_ratio,
            row["exclusion_ratio"].as_f64().unwrap(),
            STRICT_TOL,
        );
        assert_eq!(
            prof.tax_summary_note,
            row["tax_summary_note"].as_str().unwrap()
        );
    }

    let alc = build_asset_location_comparison(&baseline, "healthy_retiree_65", None).unwrap();
    let exp_alc = tc["asset_location_comparison"]["accounts"]
        .as_array()
        .unwrap();
    assert_eq!(alc.accounts.len(), 3);
    for (act, exp) in alc.accounts.iter().zip(exp_alc) {
        assert_close(
            "alc.opt_share",
            act.optimal_annuity_share,
            exp["optimal_annuity_share"].as_f64().unwrap(),
            PARITY_TOL,
        );
        assert_close(
            "alc.aew_opt",
            act.aew_optimal,
            exp["aew_optimal"].as_f64().unwrap(),
            PARITY_TOL,
        );
        assert_close(
            "alc.beq",
            act.expected_after_tax_bequest,
            exp["expected_after_tax_bequest"].as_f64().unwrap(),
            PARITY_TOL,
        );
    }
}

#[test]
fn golden_utility_lifecycle_and_optimal_shares_match_python_to_1e_6() {
    let golden = load_golden();
    let ul = &golden["utility_and_lifecycle_cases"];

    for row in ul["crra_probes"].as_array().unwrap() {
        let u = crra_utility(
            row["amount"].as_f64().unwrap(),
            row["gamma"].as_f64().unwrap(),
            row["scale"].as_f64().unwrap(),
        );
        assert_close("crra", u, row["utility"].as_f64().unwrap(), STRICT_TOL);
    }
    for row in ul["spending_probes"].as_array().unwrap() {
        let u = spending_utility(
            row["amount"].as_f64().unwrap(),
            row["target_spending"].as_f64().unwrap(),
            row["gamma"].as_f64().unwrap(),
        );
        assert_close(
            "spending_u",
            u,
            row["utility"].as_f64().unwrap(),
            STRICT_TOL,
        );
    }

    let baseline = get_preset("healthy_retiree_65").unwrap().parameters;
    let anc = default_mortality_anchors();
    let ctx = build_lifecycle_context(&baseline, None, &anc, true).unwrap();
    let (_, base_p) = best_reserve_for_alpha(&ctx, 0.0, None);
    for row in ul["allocation_probes_healthy_65"].as_array().unwrap() {
        let alpha = row["alpha"].as_f64().unwrap();
        let res_s = row["reserve_share"].as_f64().unwrap();
        let path = evaluate_allocation(&ctx, alpha, res_s, None);
        let aew = solve_aew(&ctx, path.utility, base_p.utility);
        assert_close(
            "alloc.u",
            path.utility,
            row["utility"].as_f64().unwrap(),
            PARITY_TOL,
        );
        assert_close(
            "alloc.beq",
            path.expected_bequest,
            row["expected_bequest"].as_f64().unwrap(),
            PARITY_TOL,
        );
        assert_close("alloc.aew", aew, row["aew"].as_f64().unwrap(), PARITY_TOL);
    }

    for row in ul["optimal_cases"].as_array().unwrap() {
        let id = row["case_id"].as_str().unwrap();
        let p = parse_py_params(&row["params"]);
        let allow_eq = row["allow_liquid_equities"].as_bool().unwrap();
        let b = optimize_annuitization(&p, None, None, true, allow_eq).unwrap();
        let exp = &row["optimal"];
        for (field, a) in [
            ("optimal_annuity_share", b.optimal.optimal_annuity_share),
            ("optimal_reserve_share", b.optimal.optimal_reserve_share),
            ("optimal_drawdown_share", b.optimal.optimal_drawdown_share),
            (
                "annuity_traditional_dollars",
                b.optimal.annuity_traditional_dollars,
            ),
            ("annuity_taxable_dollars", b.optimal.annuity_taxable_dollars),
            ("annuity_roth_dollars", b.optimal.annuity_roth_dollars),
            ("effective_after_tax_mwr", b.optimal.effective_after_tax_mwr),
            ("liquid_equity_weight", b.optimal.liquid_equity_weight),
            ("liquid_ce_real_return", b.optimal.liquid_ce_real_return),
            (
                "upfront_tax_cost_dollars",
                b.optimal.upfront_tax_cost_dollars,
            ),
            (
                "initial_after_tax_spia_income",
                b.optimal.initial_after_tax_spia_income,
            ),
            (
                "initial_after_tax_guaranteed_income",
                b.optimal.initial_after_tax_guaranteed_income,
            ),
            ("aew_optimal", b.optimal.aew_optimal),
            ("aew_full_spia", b.optimal.aew_full_spia),
            ("welfare_gain_dollars", b.optimal.welfare_gain_dollars),
            (
                "guaranteed_floor_share_at_85",
                b.optimal.guaranteed_floor_share_at_85,
            ),
        ] {
            assert_close(
                &format!("{id}.{field}"),
                a,
                exp[field].as_f64().unwrap(),
                PARITY_TOL,
            );
        }
    }
}

#[test]
fn golden_strategies_trajectories_bridges_and_sweeps_match_python_to_1e_6() {
    let golden = load_golden();

    for row in golden["strategy_and_trajectory_cases"].as_array().unwrap() {
        let pid = row["preset_id"].as_str().unwrap();
        let p = parse_py_params(&row["params"]);
        let (_, strategies, traj) = evaluate_strategies_with_trajectory(&p, None, None).unwrap();
        let exp_strats = row["strategies"].as_array().unwrap();
        assert_eq!(strategies.len(), 5);
        for (act, exp) in strategies.iter().zip(exp_strats) {
            assert_eq!(act.label, exp["label"].as_str().unwrap(), "{pid} label");
            assert_close(
                &format!("{pid}.{}.aew", act.label),
                act.aew,
                exp["aew"].as_f64().unwrap(),
                PARITY_TOL,
            );
            assert_close(
                &format!("{pid}.{}.init", act.label),
                act.initial_annual_real_income,
                exp["initial_annual_real_income"].as_f64().unwrap(),
                PARITY_TOL,
            );
            assert_close(
                &format!("{pid}.{}.at85", act.label),
                act.income_at_85_real,
                exp["income_at_85_real"].as_f64().unwrap(),
                PARITY_TOL,
            );
            assert_close(
                &format!("{pid}.{}.at95", act.label),
                act.income_at_95_real,
                exp["income_at_95_real"].as_f64().unwrap(),
                PARITY_TOL,
            );
            assert_close(
                &format!("{pid}.{}.beq", act.label),
                act.expected_real_bequest,
                exp["expected_real_bequest"].as_f64().unwrap(),
                PARITY_TOL,
            );
            assert_close(
                &format!("{pid}.{}.liq80", act.label),
                act.liquidity_at_age_80,
                exp["liquidity_at_age_80"].as_f64().unwrap(),
                PARITY_TOL,
            );
            assert_eq!(
                act.shortfall_age.map(u64::from),
                exp["shortfall_age"].as_u64()
            );
        }
        let exp_t = &row["trajectory"];
        assert_eq!(traj.ages.len(), exp_t["ages"].as_array().unwrap().len());
        for (i, &val) in traj.income_optimal_spia.iter().enumerate() {
            assert_close(
                &format!("{pid}.traj_opt[{i}]"),
                val,
                exp_t["income_optimal_spia"][i].as_f64().unwrap(),
                PARITY_TOL,
            );
        }
    }

    // Bridges
    let br_cases = &golden["bridge_cases"];
    for (preset_id, key) in [
        ("early_retiree_50", "early_retiree_50"),
        ("social_security_bridge", "social_security_bridge_preset"),
    ] {
        let p = get_preset(preset_id).unwrap().parameters;
        let br = evaluate_early_retirement_bridge(&p, None).unwrap().unwrap();
        let exp = &br_cases[key];
        assert_close(
            "tips_bridge_cost",
            br.tips_bridge_cost,
            exp["tips_bridge_cost"].as_f64().unwrap(),
            STRICT_TOL,
        );
        assert_close(
            "period_certain_spia_cost",
            br.period_certain_spia_cost,
            exp["period_certain_spia_cost"].as_f64().unwrap(),
            STRICT_TOL,
        );
        assert_close(
            "temp_life_mortality_credit_bps",
            br.temp_life_mortality_credit_bps,
            exp["temp_life_mortality_credit_bps"].as_f64().unwrap(),
            STRICT_TOL,
        );
    }

    let ss_def = evaluate_study_ss_bridge(30_000.0, 0.02, 0.0225, 0.05, None).unwrap();
    let exp_ss = &br_cases["social_security_default"];
    assert_close(
        "ss.bridge_tips_cost_at_67",
        ss_def.bridge_tips_cost_at_67,
        exp_ss["bridge_tips_cost_at_67"].as_f64().unwrap(),
        STRICT_TOL,
    );
    assert_close(
        "ss.mwr_delay_healthy",
        ss_def.mwr_delay_healthy,
        exp_ss["mwr_delay_healthy"].as_f64().unwrap(),
        STRICT_TOL,
    );
    assert_close(
        "ss.breakeven_age_pv",
        ss_def.breakeven_age_pv,
        exp_ss["breakeven_age_pv"].as_f64().unwrap(),
        STRICT_TOL,
    );

    // Sweeps & Waterfall
    let wf = build_puzzle_waterfall(None).unwrap();
    let exp_wf = golden["sweep_cases"]["puzzle_waterfall"]
        .as_array()
        .unwrap();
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
        assert_close(
            &format!("wf.{}.mwr", act.step_id),
            act.mwr_buyer,
            exp["mwr_buyer"].as_f64().unwrap(),
            STRICT_TOL,
        );
    }

    let sw = build_health_sweep(
        &get_preset("healthy_retiree_65").unwrap().parameters,
        &HEALTH_SWEEP_GRID,
        None,
    )
    .unwrap();
    let exp_sw = &golden["sweep_cases"]["health_sweep_healthy_65"];
    for i in 0..HEALTH_SWEEP_GRID.len() {
        assert_close(
            "sw.mwr",
            sw.mwr_buyer[i],
            exp_sw["mwr_buyer"][i].as_f64().unwrap(),
            STRICT_TOL,
        );
        assert_close(
            "sw.share",
            sw.optimal_annuity_share[i],
            exp_sw["optimal_annuity_share"][i].as_f64().unwrap(),
            PARITY_TOL,
        );
        assert_close(
            "sw.aew",
            sw.aew_optimal[i],
            exp_sw["aew_optimal"][i].as_f64().unwrap(),
            PARITY_TOL,
        );
    }
}

#[test]
fn wasm_evaluate_spia_zero_wealth_guard_extra_fields_and_batch_sparklines() {
    // $0 wealth MUST NOT error and MUST match #5 section 1 zero-wealth guard contract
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

    // Normal baseline: include_strategies = false vs true + extra WASM fields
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
    assert!(fast.optimal.base_reserve_share >= 0.0);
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

    // Batch sparkline evaluator matches single calls bit-for-bit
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

    // Single-life fallback when partner is None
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
    assert!(!solo.income_floor_series.is_empty());

    // Couples J&S: 50% / 75% / 100% survivor continuation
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
    // Payout rate strictly declines as survivor continuation increases
    assert!(direct.pricing.market_payout_rate > js_50.pricing.market_payout_rate);
    assert!(js_50.pricing.market_payout_rate > js_75.pricing.market_payout_rate);
    assert!(js_75.pricing.market_payout_rate > js_100.pricing.market_payout_rate);

    // Exact additive MWR decomposition holds for J&S too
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

    // FundingOrder::TaxableFirst triggers upfront LTCG tax while Optimal draws Traditional first ($0 upfront)
    assert_eq!(js_100.selected.upfront_tax_cost_dollars, 0.0);
    assert!(js_100_tax_first.selected.upfront_tax_cost_dollars > 5_000.0);
}

#[test]
fn spia_web_bundle_matches_golden_sections_and_strict_draft_2020_12_schema() {
    let golden = load_golden();
    let exp_bundle = &golden["bundle"];
    let bundle = build_spia_bundle("2026-01-01T00:00:00Z").expect("bundle builds cleanly");

    // Compact JSON size < 76 KB and zero NaN/Infinity
    let compact = serde_json::to_string(&bundle).unwrap();
    assert!(
        compact.len() < 76 * 1024,
        "bundle JSON must be < 76 KB, got {} bytes",
        compact.len()
    );
    let actual_val: Value = serde_json::from_str(&compact).unwrap();

    // All 8 deterministic sections match Python bundle exactly!
    for section in [
        "meta",
        "presets",
        "puzzle_waterfall",
        "social_security_bridge",
        "early_retirement_bridge",
        "asset_location_comparison",
        "health_sweep",
        "product_landscape",
    ] {
        assert_eq!(
            actual_val[section], exp_bundle[section],
            "SpiaWebBundle.{section} drifted from Python golden bundle"
        );
    }

    // Stochastic validation section satisfies all contract & calibration dominance invariants
    let val = &bundle.validation;
    assert_eq!(val.simulation_config.n_draws, 2_000);
    assert_eq!(val.strategy_outcomes.len(), 5);
    for row in &val.strategy_outcomes {
        let s = &row.real_income_at_90;
        assert!(s.ci_low <= s.median && s.median <= s.ci_high);
        assert!(s.n_draws >= 1);
    }
    assert!(val.survival_calibration[0].brier_score < val.survival_calibration[1].brier_score);
    assert!(val.survival_calibration[1].brier_score < val.survival_calibration[2].brier_score);
    assert!(val.survival_calibration[0].log_loss < val.survival_calibration[1].log_loss);
    assert!(val.shortfall_calibration[0].brier_score < val.shortfall_calibration[1].brier_score);
    assert!(val.shortfall_calibration[0].brier_score < val.shortfall_calibration[2].brier_score);

    // Strict deny_unknown_fields and schema_version constant enforcement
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
        fn has_format(v: &Value) -> bool {
            match v {
                Value::Object(m) => m.contains_key("format") || m.values().any(has_format),
                Value::Array(a) => a.iter().any(has_format),
                _ => false,
            }
        }
        assert!(
            !has_format(&schema),
            "schema must have zero format keywords for Ajv2020 strict mode"
        );
    }
}
