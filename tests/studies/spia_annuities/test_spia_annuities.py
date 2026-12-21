"""Comprehensive offline unit tests for Study 03 (SPIAs & The Annuity Puzzle)."""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import pairwise

import pytest

from decision_lab.studies.spia_annuities import (
    DEFAULT_MORTALITY_ANCHORS,
    DEFAULT_PAYOFF_ASSUMPTIONS,
    HISTORICAL_SP500_TOTAL_RETURNS,
    HISTORICAL_TBOND_10Y_RETURNS,
    LIMRA_2025_SEGMENTS,
    PRESETS,
    PRODUCT_CATALOG,
    SpiaParams,
    annual_qx_at_age,
    build_health_sweep,
    build_payoff_curve,
    build_product_landscape,
    build_puzzle_waterfall,
    crra_utility,
    evaluate_four_strategies,
    evaluate_historical_backtest,
    evaluate_social_security_bridge,
    evaluate_spia_validation,
    fia_floor_net_return,
    get_preset,
    index_fund_net_return,
    optimize_annuitization,
    price_return_from_total_return,
    price_spia,
    rila_buffer_net_return,
    survival_curve,
)


def test_mortality_tables_match_ssa_2023_and_soa_2012_iam_calibration() -> None:
    """Piecewise log-linear interpolation reproduces verified SSA 2023 and SOA 2012 IAM Basic benchmarks."""
    ssa_m = survival_curve(65, "male", basis="general_pop")
    ssa_f = survival_curve(65, "female", basis="general_pop")
    iam_m = survival_curve(65, "male", basis="annuitant")
    iam_f = survival_curve(65, "female", basis="annuitant")

    assert ssa_m.life_expectancy == pytest.approx(18.11, abs=0.05)
    assert ssa_f.life_expectancy == pytest.approx(20.65, abs=0.05)
    assert iam_m.life_expectancy == pytest.approx(21.45, abs=0.05)
    assert iam_f.life_expectancy == pytest.approx(23.34, abs=0.05)

    assert ssa_m.prob_survive_85 == pytest.approx(0.448, abs=0.005)
    assert ssa_m.prob_survive_90 == pytest.approx(0.241, abs=0.005)
    assert ssa_f.prob_survive_90 == pytest.approx(0.348, abs=0.005)
    assert iam_m.prob_survive_85 > ssa_m.prob_survive_85
    assert iam_f.prob_survive_90 > ssa_f.prob_survive_90

    # Survival strictly decreases from 1.0 to 0.0 and death probabilities sum to 1.0
    for curve in (ssa_m, ssa_f, iam_m, iam_f):
        assert curve.survival[0] == 1.0
        assert curve.survival[-1] == 0.0
        assert all(a > b for a, b in pairwise(curve.survival))
        assert sum(curve.death_probs) == pytest.approx(1.0, rel=1e-12)

    # Exact proportional-hazard identity: S(t; h) == S(t; 1.0)^h
    healthy = survival_curve(65, "male", basis="general_pop", health_multiplier=0.70)
    impaired = survival_curve(65, "male", basis="general_pop", health_multiplier=1.40)
    assert healthy.life_expectancy > ssa_m.life_expectancy > impaired.life_expectancy
    for s_base, s_h in zip(ssa_m.survival, healthy.survival, strict=True):
        assert s_h == pytest.approx(s_base**0.70, rel=1e-10, abs=1e-12)

    with pytest.raises(ValueError, match="age"):
        annual_qx_at_age(40, "male")
    with pytest.raises(ValueError, match="health_multiplier"):
        survival_curve(65, "male", health_multiplier=0.10)
    with pytest.raises(ValueError, match="purchase_age"):
        survival_curve(90, "male")


def test_spia_mwr_decomposition_identity_and_finkelstein_poterba_selection_statics() -> None:
    """MWR wedges sum identically to buyer MWR and obey Finkelstein & Poterba (2004) contract statics."""
    male_nom = price_spia(
        SpiaParams(
            purchase_age=65,
            sex="male",
            real_rate=0.02,
            inflation_rate=0.0225,
            insurer_load=0.05,
            cola_mode="nominal",
            period_certain_years=0,
            health_multiplier=1.0,
        )
    )
    male_10yr = price_spia(
        SpiaParams(
            purchase_age=65,
            sex="male",
            real_rate=0.02,
            inflation_rate=0.0225,
            insurer_load=0.05,
            cola_mode="nominal",
            period_certain_years=10,
            health_multiplier=1.0,
        )
    )
    male_3pct = price_spia(
        SpiaParams(
            purchase_age=65,
            sex="male",
            real_rate=0.02,
            inflation_rate=0.0225,
            insurer_load=0.05,
            cola_mode="fixed_3pct",
            period_certain_years=0,
            health_multiplier=1.0,
        )
    )
    male_real = price_spia(
        SpiaParams(
            purchase_age=65,
            sex="male",
            real_rate=0.02,
            inflation_rate=0.0225,
            insurer_load=0.05,
            cola_mode="real_cpi",
            period_certain_years=0,
            health_multiplier=0.72,
        )
    )

    for res in (male_nom, male_10yr, male_3pct, male_real):
        reconstructed = (
            res.mwr_actuarially_fair + res.load_wedge + res.adverse_selection_wedge + res.health_selection_edge
        )
        assert reconstructed == pytest.approx(res.mwr_buyer, rel=1e-12)
        assert res.load_wedge == pytest.approx(-0.05, rel=1e-12)
        assert res.adverse_selection_wedge < 0.0

    # Empirical calibration matches Mitchell et al. (1999) / Poterba & Solomon (2025)
    assert male_nom.mwr_general_pop == pytest.approx(0.842, abs=0.005)
    assert male_nom.adverse_selection_wedge == pytest.approx(-0.108, abs=0.005)
    assert male_nom.market_payout_rate == pytest.approx(0.0700, abs=0.001)

    # Finkelstein & Poterba (2004): 10-year guarantee narrows selection wedge; back-loaded COLA widens it
    assert abs(male_10yr.adverse_selection_wedge) < abs(male_nom.adverse_selection_wedge)
    assert abs(male_3pct.adverse_selection_wedge) > abs(male_nom.adverse_selection_wedge)

    # Healthy buyer (h=0.72) gets positive health selection edge and beats TIPS ladder in real payout
    assert male_real.health_selection_edge > 0.08
    assert male_real.mortality_credit_rate_boost > 0.01


def test_social_security_67_to_70_bridge_beats_private_real_spia() -> None:
    """Statutory SSA DRC (+8%/yr real) delivers higher real payout & MWR than a private age-70 real SPIA."""
    ss = evaluate_social_security_bridge(pia_annual_real=30_000.0, real_rate=0.02, inflation_rate=0.0225)
    by_age = {opt.claim_age: opt for opt in ss.claiming_options}

    assert by_age[62].benefit_factor == pytest.approx(0.70)
    assert by_age[67].benefit_factor == pytest.approx(1.00)
    assert by_age[70].benefit_factor == pytest.approx(1.24)
    assert by_age[70].annual_real_benefit / by_age[62].annual_real_benefit == pytest.approx(1.24 / 0.70)

    assert ss.implied_real_payout_rate_on_bridge_67 == pytest.approx(0.0824, abs=0.002)
    assert ss.implied_immediate_real_payout_rate_at_70 > ss.private_real_spia_payout_rate_at_70 + 0.01
    assert ss.mwr_delay_general_pop > ss.mwr_private_real_spia_general_pop + 0.12
    assert ss.mwr_delay_healthy > 1.05
    assert ss.mwr_delay_female > 1.02
    assert ss.breakeven_age_real == pytest.approx(82.5, abs=0.05)
    assert ss.breakeven_age_pv == pytest.approx(84.87, abs=0.15)


def test_yaari_limit_bequest_liquidity_tradeoff_and_puzzle_waterfall() -> None:
    """Pure Yaari limit predicts 100% annuitization; real-world frictions monotonically pull share down."""
    # CRRA continuity across log utility gamma = 1.0
    assert crra_utility(50_000.0, 1.0) == pytest.approx(0.0, abs=1e-12)
    assert math.isfinite(crra_utility(75_000.0, 1.0))
    assert crra_utility(100_000.0, 3.0) > crra_utility(50_000.0, 3.0)

    yaari_anchors = replace(
        DEFAULT_MORTALITY_ANCHORS,
        annuitant_male_qx=DEFAULT_MORTALITY_ANCHORS.male_qx,
        annuitant_female_qx=DEFAULT_MORTALITY_ANCHORS.female_qx,
    )
    p_yaari = SpiaParams(
        purchase_age=65,
        sex="unisex",
        wealth=500_000.0,
        ss_annual_real=0.0,
        real_rate=0.02,
        inflation_rate=0.0225,
        insurer_load=0.0,
        cola_mode="real_cpi",
        health_multiplier=1.0,
        risk_aversion=3.0,
        bequest_strength=0.0,
        liquidity_shock_share=0.0,
    )
    opt_y, _, _, _ = optimize_annuitization(p_yaari, anchors=yaari_anchors)
    assert opt_y.optimal_annuity_share == pytest.approx(1.0)
    assert opt_y.aew_optimal > 1.45

    # Adding Social Security reduces AEW
    opt_ss, _, _, _ = optimize_annuitization(replace(p_yaari, ss_annual_real=28_000.0), anchors=yaari_anchors)
    assert opt_ss.aew_optimal < opt_y.aew_optimal

    # Adding strong bequest + LTC shock lowers optimal share sharply and makes 100% SPIA worse than optimal
    p_beq = get_preset("bequest_and_liquidity").parameters
    opt_beq, _, _, _ = optimize_annuitization(p_beq)
    assert opt_beq.optimal_annuity_share < 0.55
    assert opt_beq.aew_full_spia < 0.70

    # Puzzle waterfall decomposes monotonically from 100% down to observed 3.5% U.S. SCF ownership
    wf = build_puzzle_waterfall()
    assert len(wf) == 6
    assert wf[0].optimal_annuity_share == pytest.approx(1.0)
    assert wf[-1].optimal_annuity_share == pytest.approx(0.035)
    assert wf[-1].is_empirical_benchmark is True
    for prev, nxt in pairwise(wf):
        assert nxt.optimal_annuity_share <= prev.optimal_annuity_share + 1e-9
        assert nxt.delta_share == pytest.approx(nxt.optimal_annuity_share - prev.optimal_annuity_share, abs=1e-9)


def test_presets_health_sweep_monotonicity_and_four_strategies() -> None:
    """All 6 presets have verified citations, valid 4-strategy comparisons, and monotonic health sweeps."""
    expected_ids = {
        "healthy_retiree_65",
        "social_security_bridge",
        "adverse_selection_avg",
        "high_longevity_female",
        "inflation_shock",
        "bequest_and_liquidity",
    }
    assert {p.id for p in PRESETS} == expected_ids
    with pytest.raises(KeyError, match="Unknown preset"):
        get_preset("does_not_exist")

    for preset in PRESETS:
        assert len(preset.citations) >= 3
        assert all(c.url and c.url.startswith("https://") for c in preset.citations)
        opt, strats, traj = evaluate_four_strategies(preset.parameters)
        assert len(strats) == 4
        assert [s.strategy_id for s in strats] == [
            "self_insure_60_40",
            "tips_ladder",
            "optimal_partial_spia",
            "full_spia",
        ]
        assert opt.aew_optimal >= 1.0
        assert len(traj.ages) == len(traj.survival_buyer) == len(traj.income_tips_ladder)
        assert traj.ages[0] == preset.parameters.purchase_age
        assert traj.ages[-1] == 100

        # Health sweep: higher mortality multiplier decreases MWR, life expectancy, and optimal share smoothly
        sweep = build_health_sweep(preset.parameters)
        assert all(a > b for a, b in pairwise(sweep.mwr_buyer))
        assert all(a > b for a, b in pairwise(sweep.life_expectancy))
        assert all(b <= a + 1e-9 for a, b in pairwise(sweep.optimal_annuity_share))
        assert max(a - b for a, b in pairwise(sweep.optimal_annuity_share)) <= 0.20
        assert sweep.optimal_annuity_share[0] > sweep.optimal_annuity_share[-1]


def test_monte_carlo_validation_determinism_and_proper_scoring_dominance() -> None:
    """Validation is deterministic and calibrated models strictly dominate naive baselines on Brier & log loss."""
    baseline = get_preset("healthy_retiree_65").parameters
    v1 = evaluate_spia_validation(baseline)
    v2 = evaluate_spia_validation(baseline)
    assert v1 == v2

    surv = {row["model"]: row for row in v1["survival_calibration"]}
    assert surv["health_adjusted_actuarial"]["brier_score"] < surv["general_pop_unisex"]["brier_score"]
    assert surv["health_adjusted_actuarial"]["log_loss"] < surv["general_pop_unisex"]["log_loss"]
    assert surv["general_pop_unisex"]["brier_score"] < surv["naive_life_expectancy"]["brier_score"]
    assert surv["general_pop_unisex"]["log_loss"] < surv["naive_life_expectancy"]["log_loss"]

    sf = {row["model"]: row for row in v1["shortfall_calibration"]}
    assert sf["calibrated_joint_model"]["brier_score"] < sf["constant_base_rate"]["brier_score"]
    assert sf["calibrated_joint_model"]["log_loss"] < sf["constant_base_rate"]["log_loss"]
    assert sf["calibrated_joint_model"]["brier_score"] < sf["deterministic_mean_return"]["brier_score"]
    assert sf["calibrated_joint_model"]["log_loss"] < sf["deterministic_mean_return"]["log_loss"]

    strats = {row["strategy_id"]: row for row in v1["strategy_outcomes"]}
    opt_vs_tips = strats["optimal_partial_spia"]["realized_utility_gain_vs_tips_pct"]
    opt_vs_60_40 = strats["optimal_partial_spia"]["realized_utility_gain_vs_60_40_pct"]
    assert opt_vs_tips["mean"] > 0.0
    assert opt_vs_tips["prob_positive"] > 0.65
    assert opt_vs_60_40["mean"] > 0.0
    assert strats["optimal_partial_spia"]["shortfall_prob"] < strats["tips_ladder"]["shortfall_prob"]


def test_spia_params_input_validation_guards() -> None:
    """SpiaParams rejects invalid ages, rates, loads, horizons, and non-finite inputs."""
    with pytest.raises(ValueError, match="purchase_age"):
        SpiaParams(purchase_age=45)
    with pytest.raises(ValueError, match="wealth"):
        SpiaParams(wealth=0.0)
    with pytest.raises(ValueError, match="ss_annual_real"):
        SpiaParams(ss_annual_real=-100.0)
    with pytest.raises(ValueError, match="planning_age"):
        SpiaParams(purchase_age=75, planning_age=75)
    with pytest.raises(ValueError, match="insurer_load"):
        SpiaParams(insurer_load=0.35)
    with pytest.raises(ValueError, match="risk_aversion"):
        SpiaParams(risk_aversion=0.5)


def test_product_landscape_payoff_identities_and_grid() -> None:
    """1-year payoff curves satisfy exact FIA floor, RILA 10% buffer, cap, and dividend-drag identities."""
    assumptions = DEFAULT_PAYOFF_ASSUMPTIONS
    div = assumptions.dividend_yield_modern
    curve = build_payoff_curve(assumptions)

    assert len(curve.sp500_total_return) == 41
    assert curve.sp500_total_return[0] == pytest.approx(-0.40)
    assert curve.sp500_total_return[-1] == pytest.approx(0.40)
    assert all(b > a for a, b in pairwise(curve.sp500_total_return))

    # Exact FIA 0% floor across all negative price returns and cap at fia_cap on big rallies
    for tr, fia_r, rila_r, bond_r in zip(
        curve.sp500_total_return, curve.fia_0_floor, curve.rila_10_buffer, curve.fixed_treasury, strict=True
    ):
        pr = price_return_from_total_return(tr, div)
        assert fia_r >= 0.0
        assert fia_r <= assumptions.fia_cap + 1e-12
        assert rila_r <= assumptions.rila_cap + 1e-12
        assert bond_r == pytest.approx(assumptions.nominal_bond_yield)
        if pr <= 0.0:
            assert fia_r == pytest.approx(0.0)

    # Exact RILA 10% buffer behavior: absorbs [-10%, 0%] price losses and passes exact tail loss beyond -10%
    for price_loss in (0.0, -0.05, -0.10):
        tr_for_loss = (1.0 + price_loss) * (1.0 + div) - 1.0
        assert rila_buffer_net_return(tr_for_loss, dividend_yield=div, buffer=0.10, cap=0.16) == pytest.approx(
            0.0, abs=1e-12
        )
        assert fia_floor_net_return(tr_for_loss, dividend_yield=div, floor=0.0, cap=0.085) == pytest.approx(
            0.0, abs=1e-12
        )

    tr_minus_30_price = (1.0 - 0.30) * (1.0 + div) - 1.0
    assert rila_buffer_net_return(tr_minus_30_price, dividend_yield=div, buffer=0.10, cap=0.16) == pytest.approx(
        -0.20, abs=1e-12
    )
    assert fia_floor_net_return(tr_minus_30_price, dividend_yield=div, floor=0.0, cap=0.085) == pytest.approx(
        0.0, abs=1e-12
    )

    # Index fund captures dividends on flat price years and beats both capped wrappers in strong bull years
    assert index_fund_net_return(div) > rila_buffer_net_return(div, dividend_yield=div) == pytest.approx(0.0)
    assert index_fund_net_return(0.30) > rila_buffer_net_return(0.30) > fia_floor_net_return(0.30)
    assert rila_buffer_net_return(0.30) == pytest.approx(assumptions.rila_cap)
    assert fia_floor_net_return(0.30) == pytest.approx(assumptions.fia_cap)


def test_product_landscape_historical_backtest_damodaran_1928_2025() -> None:
    """Embedded 1928-2025 Damodaran returns match published cumulative values and realistic strategy ordering."""
    assert len(HISTORICAL_SP500_TOTAL_RETURNS) == 98
    assert len(HISTORICAL_TBOND_10Y_RETURNS) == 98

    # Verify cumulative $100 growth reproduces published Damodaran (NYU Stern, Jan. 2026) annual returns
    sp_cum = 100.0 * math.prod(1.0 + r for r in HISTORICAL_SP500_TOTAL_RETURNS)
    tb_cum_2024 = 100.0 * math.prod(1.0 + r for r in HISTORICAL_TBOND_10Y_RETURNS[:-1])
    tb_cum_2025 = tb_cum_2024 * (1.0 + HISTORICAL_TBOND_10Y_RETURNS[-1])
    assert sp_cum == pytest.approx(1_157_598.95, rel=0.002)
    assert tb_cum_2024 == pytest.approx(7_159.45, rel=0.001)
    assert tb_cum_2025 == pytest.approx(7_159.45 * 1.0780, rel=0.001)

    rows, rila_cagr_lr, fia_cagr_lr = evaluate_historical_backtest()
    by_id = {row.strategy_id: row for row in rows}

    assert by_id["index_fund"].cagr > by_id["rila_10_buffer"].cagr > by_id["fia_0_floor"].cagr
    assert by_id["fia_0_floor"].cagr > by_id["fixed_treasury"].cagr
    assert by_id["index_fund"].cagr == pytest.approx(0.0997, abs=0.002)
    assert by_id["fixed_treasury"].cagr == pytest.approx(0.0453, abs=0.002)

    # FIA 0% floor never posts a negative year; RILA still suffers deep crash tail losses (1931)
    assert by_id["fia_0_floor"].worst_1yr_return == pytest.approx(0.0, abs=1e-12)
    assert by_id["fia_0_floor"].pct_negative_years == pytest.approx(0.0, abs=1e-12)
    assert by_id["rila_10_buffer"].worst_1yr_return < -0.30
    assert by_id["index_fund"].worst_1yr_return < by_id["rila_10_buffer"].worst_1yr_return
    assert by_id["index_fund"].median_10yr_ending_value > by_id["rila_10_buffer"].median_10yr_ending_value
    assert by_id["rila_10_buffer"].median_10yr_ending_value > by_id["fia_0_floor"].median_10yr_ending_value
    assert by_id["rila_10_buffer"].worst_10yr_ending_value < by_id["index_fund"].worst_10yr_ending_value

    # Long-run historical 3.4% dividend drag reduces both RILA and FIA CAGRs below modern 1.5% drag
    assert rila_cagr_lr < by_id["rila_10_buffer"].cagr
    assert fia_cagr_lr < by_id["fia_0_floor"].cagr


def test_product_landscape_market_mix_and_catalog_integrity() -> None:
    """LIMRA 2025 sales segments sum cleanly to $464.1B / 100% and cover all 6 insurance/annuity products."""
    landscape = build_product_landscape()
    mix = landscape["market_sales_mix"]

    assert mix["year"] == 2025
    assert mix["total_sales_billions"] == pytest.approx(464.1)
    assert sum(seg.sales_billions for seg in LIMRA_2025_SEGMENTS) == pytest.approx(464.1, abs=0.1)
    assert sum(seg.share_pct for seg in LIMRA_2025_SEGMENTS) == pytest.approx(100.0, abs=0.1)
    assert mix["spia_share_pct"] == pytest.approx(3.1)

    expected_product_ids = ["spia", "term_life", "whole_life", "fia", "rila", "variable_annuity"]
    assert [p.id for p in PRODUCT_CATALOG] == expected_product_ids
    assert [p["id"] for p in landscape["products"]] == expected_product_ids
    assert all(len(p["citation_ids"]) >= 2 for p in landscape["products"])
