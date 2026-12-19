"""Comprehensive offline unit tests for Study 02: Bayesian screening & asymmetric thresholds."""

from __future__ import annotations

import json
import math
from itertools import pairwise
from pathlib import Path

import pytest
from scipy.stats import multivariate_normal, norm

from decision_lab.studies.screening_thresholds import (
    PRESETS,
    BinormalScenario,
    CostStructure,
    TestOperatingChars,
    bivariate_normal_joint_prob,
    compute_diagnostic_metrics,
    evaluate_binormal_calibration,
    expected_loss_all_regimes,
    export_screening_bundle,
    get_preset,
    optimal_regime,
    regime_map_intervals,
    single_test_thresholds,
    two_stage_effective_chars,
)
from decision_lab.studies.screening_thresholds.calibration import score_threshold_from_prob
from tests.studies.nfl_fourth_down.pbp_fixtures import reject_non_finite


def test_exact_bayes_identities_classic_base_rate_illusion() -> None:
    """p=0.001, Se=0.99, Sp=0.99 => exact PPV = 99/1098 ≈ 0.09016393."""
    m = compute_diagnostic_metrics(0.001, 0.99, 0.99, cohort_size=1000.0)
    assert m.tp == pytest.approx(0.99, rel=1e-12)
    assert m.fn == pytest.approx(0.01, rel=1e-12)
    assert m.fp == pytest.approx(9.99, rel=1e-12)
    assert m.tn == pytest.approx(989.01, rel=1e-12)
    assert m.tp + m.fp + m.fn + m.tn == pytest.approx(1000.0, rel=1e-12)
    assert m.flagged == pytest.approx(10.98, rel=1e-12)
    assert m.ppv == pytest.approx(99.0 / 1098.0, rel=1e-12)
    assert m.fdr == pytest.approx(1.0 - 99.0 / 1098.0, rel=1e-12)
    assert m.npv == pytest.approx(989.01 / 989.02, rel=1e-12)
    assert m.for_rate == pytest.approx(0.01 / 989.02, rel=1e-12)
    assert m.lr_pos == pytest.approx(99.0, rel=1e-12)
    assert m.lr_neg == pytest.approx(0.01 / 0.99, rel=1e-12)
    assert m.fp_per_tp == pytest.approx(999.0 / 99.0, rel=1e-12)


def test_diagnostic_metrics_boundary_fpr_underflow_and_nan_inf_guards() -> None:
    m0 = compute_diagnostic_metrics(0.0, 0.9, 0.9)
    assert m0.ppv == 0.0 and m0.npv == 1.0 and m0.fp_per_tp is None

    m1 = compute_diagnostic_metrics(1.0, 0.9, 0.9)
    assert m1.ppv == 1.0 and m1.npv == 0.0 and m1.fp_per_tp == 0.0

    # Explicit fpr prevents float64 lr_pos = inf when effective_specificity underflows to 1.0
    m_tiny = compute_diagnostic_metrics(0.01, 0.9, 1.0, fpr=1e-18)
    assert math.isfinite(m_tiny.lr_pos)
    assert m_tiny.lr_pos == pytest.approx(0.9 / 1e-18)

    for bad_prev in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="prevalence"):
            compute_diagnostic_metrics(bad_prev, 0.9, 0.9)
    for bad_cost in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="cost"):
            TestOperatingChars(sensitivity=0.9, specificity=0.9, cost=bad_cost)
    with pytest.raises(ValueError, match="sensitivity"):
        TestOperatingChars(sensitivity=1.0, specificity=0.9)
    for bad_c in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="fp_cost"):
            CostStructure(fp_cost=bad_c, fn_cost=10.0)
        with pytest.raises(ValueError, match="fn_cost"):
            CostStructure(fp_cost=1.0, fn_cost=bad_c)
    with pytest.raises(KeyError, match="Unknown preset"):
        get_preset("does_not_exist")


def test_bivariate_normal_quadrature_matches_scipy_and_handles_extremes() -> None:
    """Plackett 32-point Gauss-Legendre integral matches scipy across negative, high, and extreme inputs."""
    cases = [
        (0.99, 0.98, 0.0),
        (0.99, 0.98, 0.25),
        (0.01, 0.005, 0.20),
        (0.01, 0.005, 0.50),
        (0.12, 0.59, 0.10),
        (0.12, 0.10, 0.35),
        (0.72, 0.93, 0.85),
        (0.30, 0.40, -0.50),
        (0.80, 0.20, -0.75),
    ]
    for p1, p2, rho in cases:
        got = bivariate_normal_joint_prob(p1, p2, rho)
        if rho == 0.0:
            expected = p1 * p2
        else:
            a, b = float(norm.ppf(p1)), float(norm.ppf(p2))
            expected = float(multivariate_normal.cdf([a, b], mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]]))
        assert got == pytest.approx(expected, abs=1e-6, rel=1e-5)

    # Subnormal p1/p2 must remain finite and respect Fréchet bounds [0, min(p1, p2)]
    for tiny in (1e-320, 5e-324):
        sub = bivariate_normal_joint_prob(tiny, 0.5, 0.4)
        assert math.isfinite(sub) and 0.0 <= sub <= tiny
    assert bivariate_normal_joint_prob(0.0, 0.5, 0.4) == 0.0
    assert bivariate_normal_joint_prob(1.0, 0.35, 0.4) == pytest.approx(0.35)

    for bad_args in (
        (float("nan"), 0.5, 0.2),
        (0.5, float("inf"), 0.2),
        (0.5, 0.5, float("nan")),
        (0.5, 0.5, 0.99),
    ):
        with pytest.raises(ValueError):
            bivariate_normal_joint_prob(*bad_args)


def test_regime_dominance_transitions_and_exact_intervals() -> None:
    preset = get_preset("rare_disease")
    p_test, p_star, p_treat = single_test_thresholds(preset.test1, preset.costs)
    assert p_star == pytest.approx(10.0 / 110.0, rel=1e-12)
    assert 0.0 < p_test < p_star < p_treat < 1.0

    low_losses = expected_loss_all_regimes(1e-5, preset.test1, preset.test2, preset.costs, rho=0.2)
    high_losses = expected_loss_all_regimes(0.95, preset.test1, preset.test2, preset.costs, rho=0.2)
    assert optimal_regime(low_losses) == "never_test"
    assert optimal_regime(high_losses) == "always_intervene"

    bench_losses = expected_loss_all_regimes(
        preset.prevalence, preset.test1, preset.test2, preset.costs, rho=preset.default_rho
    )
    assert bench_losses["single_test"] > bench_losses["never_test"]
    assert bench_losses["two_stage_confirm"] < bench_losses["never_test"]

    intervals = regime_map_intervals(preset.test1, preset.test2, preset.costs, rho=preset.default_rho)
    assert intervals[0].p_min == 0.0
    assert intervals[-1].p_max == 1.0
    for prev, nxt in pairwise(intervals):
        assert prev.p_max == nxt.p_min
        assert prev.regime != nxt.regime
    for iv in intervals:
        mid = 0.5 * (iv.p_min + iv.p_max)
        losses = expected_loss_all_regimes(mid, preset.test1, preset.test2, preset.costs, rho=preset.default_rho)
        assert optimal_regime(losses) == iv.regime

    expensive = TestOperatingChars(sensitivity=0.80, specificity=0.80, cost=50.0)
    pt_exp, _, ptr_exp = single_test_thresholds(expensive, preset.costs)
    assert pt_exp >= ptr_exp
    exp_intervals = regime_map_intervals(expensive, preset.test2, preset.costs, rho=0.0)
    assert all(iv.regime != "single_test" for iv in exp_intervals)


def test_correlated_error_rho_attenuates_two_stage_benefit() -> None:
    """Increasing rho in [0, 0.5] increases joint FPR, drops PPV2, and erodes Test 2 savings."""
    rhos = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    for preset_id in ("rare_disease", "psa_screening", "whole_body_mri", "payment_fraud", "ai_escalation"):
        preset = get_preset(preset_id)
        fprs, ppvs, losses, savings = [], [], [], []
        for rho in rhos:
            two = two_stage_effective_chars(preset.test1, preset.test2, rho=rho)
            m = compute_diagnostic_metrics(
                preset.prevalence, two.effective_sensitivity, two.effective_specificity, fpr=two.joint_fpr
            )
            l_all = expected_loss_all_regimes(preset.prevalence, preset.test1, preset.test2, preset.costs, rho=rho)
            fprs.append(two.joint_fpr)
            ppvs.append(m.ppv)
            losses.append(l_all["two_stage_confirm"])
            savings.append(l_all["single_test"] - l_all["two_stage_confirm"])

        assert all(a < b for a, b in pairwise(fprs))
        assert all(a > b for a, b in pairwise(ppvs))
        assert all(a < b for a, b in pairwise(losses))
        assert all(a > b for a, b in pairwise(savings))


def test_binormal_calibration_validation_and_cost_optimal_dominance() -> None:
    with pytest.raises(ValueError, match="fp_cost"):
        BinormalScenario(fp_cost=0.0)
    with pytest.raises(ValueError, match="fn_cost"):
        BinormalScenario(fn_cost=float("inf"))
    with pytest.raises(ValueError, match="auc"):
        BinormalScenario(auc=0.5)
    assert score_threshold_from_prob(0.0, prevalence=0.01, mu=1.8) == float("-inf")
    assert score_threshold_from_prob(1.0, prevalence=0.01, mu=1.8) == float("inf")
    with pytest.raises(ValueError, match="finite"):
        score_threshold_from_prob(float("nan"), prevalence=0.01, mu=1.8)

    res1 = evaluate_binormal_calibration(BinormalScenario())
    res2 = evaluate_binormal_calibration(BinormalScenario())
    assert res1 == res2

    scoring = {row["model"]: row for row in res1["probability_scoring"]}
    assert scoring["calibrated_bayes"]["brier_score"] < scoring["base_rate_only"]["brier_score"]
    assert scoring["calibrated_bayes"]["log_loss"] < scoring["base_rate_only"]["log_loss"]
    assert scoring["calibrated_bayes"]["brier_score"] < scoring["balanced_uncalibrated"]["brier_score"]
    assert scoring["calibrated_bayes"]["log_loss"] < scoring["balanced_uncalibrated"]["log_loss"]

    policies = {row["policy"]: row for row in res1["threshold_policies"]}
    cost_loss = policies["cost_optimal"]["expected_loss_per_1000"]
    for other in ("accuracy_optimal", "f1_optimal", "youden_j", "never_intervene"):
        assert cost_loss < policies[other]["expected_loss_per_1000"]

    assert policies["accuracy_optimal"]["accuracy"] > policies["cost_optimal"]["accuracy"]
    assert policies["cost_optimal"]["ev_gain_vs_accuracy_per_1000"]["mean"] > 0.0
    assert policies["cost_optimal"]["ev_gain_vs_accuracy_per_1000"]["prob_positive"] == 1.0
    assert policies["youden_j"]["expected_loss_per_1000"] > policies["never_intervene"]["expected_loss_per_1000"]


def test_presets_prose_parity_at_default_rho_and_mammography_contrast() -> None:
    expected_ids = {
        "psa_screening",
        "mammography_40s",
        "mammography_60s",
        "whole_body_mri",
        "rare_disease",
        "payment_fraud",
        "ai_escalation",
    }
    assert {p.id for p in PRESETS} == expected_ids
    for preset in PRESETS:
        assert 0.0 < preset.prevalence < 0.5
        assert preset.test1.sensitivity + preset.test1.specificity > 1.0
        assert preset.test2.sensitivity + preset.test2.specificity > 1.0
        assert 0.0 <= preset.default_rho <= 0.5
        assert len(preset.citations) >= 2

    m40, m60 = get_preset("mammography_40s"), get_preset("mammography_60s")
    d40 = compute_diagnostic_metrics(m40.prevalence, m40.test1.sensitivity, m40.test1.specificity)
    d60 = compute_diagnostic_metrics(m60.prevalence, m60.test1.sensitivity, m60.test1.specificity)
    assert m60.prevalence > 2.0 * m40.prevalence
    assert d60.ppv > 2.5 * d40.ppv

    # Pin psa_screening exact numbers at BOTH rho=0.0 and default_rho=0.10 (matching preset prose!)
    psa = get_preset("psa_screening")
    psa_single = compute_diagnostic_metrics(psa.prevalence, psa.test1.sensitivity, psa.test1.specificity)
    psa_two_0 = two_stage_effective_chars(psa.test1, psa.test2, rho=0.0)
    psa_two_rho = two_stage_effective_chars(psa.test1, psa.test2, rho=psa.default_rho)
    psa_m0 = compute_diagnostic_metrics(
        psa.prevalence, psa_two_0.effective_sensitivity, psa_two_0.effective_specificity, fpr=psa_two_0.joint_fpr
    )
    psa_mrho = compute_diagnostic_metrics(
        psa.prevalence,
        psa_two_rho.effective_sensitivity,
        psa_two_rho.effective_specificity,
        fpr=psa_two_rho.joint_fpr,
    )
    assert 100.0 * (1.0 - psa_m0.fp / psa_single.fp) == pytest.approx(41.0, abs=0.1)
    assert 100.0 * (1.0 - psa_mrho.fp / psa_single.fp) == pytest.approx(34.6, abs=0.1)
    psa_losses_0 = expected_loss_all_regimes(psa.prevalence, psa.test1, psa.test2, psa.costs, rho=0.0)
    psa_losses_rho = expected_loss_all_regimes(
        psa.prevalence, psa.test1, psa.test2, psa.costs, rho=psa.default_rho
    )
    assert optimal_regime(psa_losses_0) == "two_stage_confirm"
    assert optimal_regime(psa_losses_rho) == "never_test"
    assert psa_losses_rho["two_stage_confirm"] == pytest.approx(0.21272, abs=1e-4)

    # Pin ai_escalation exact 2.31x false-escalation jump at default_rho=0.35 (matching preset prose!)
    ai = get_preset("ai_escalation")
    ai_two_0 = two_stage_effective_chars(ai.test1, ai.test2, rho=0.0)
    ai_two_rho = two_stage_effective_chars(ai.test1, ai.test2, rho=ai.default_rho)
    ai_m0 = compute_diagnostic_metrics(
        ai.prevalence, ai_two_0.effective_sensitivity, ai_two_0.effective_specificity, fpr=ai_two_0.joint_fpr
    )
    ai_mrho = compute_diagnostic_metrics(
        ai.prevalence, ai_two_rho.effective_sensitivity, ai_two_rho.effective_specificity, fpr=ai_two_rho.joint_fpr
    )
    assert ai_mrho.fp / ai_m0.fp == pytest.approx(2.31, abs=0.02)
    assert ai_mrho.ppv == pytest.approx(0.38248, abs=1e-4)
    assert "38.2%" in ai.summary


def test_whole_body_mri_preset_incidentaloma_harm_and_risk_flip() -> None:
    mri = get_preset("whole_body_mri")
    assert {"kwee_kwee_2019", "zugni_2020", "gibson_bmj_2018", "acr_wbmri_2023"} <= {c.id for c in mri.citations}
    assert all(c.url and c.url.startswith("https://") for c in mri.citations)

    m1 = compute_diagnostic_metrics(mri.prevalence, mri.test1.sensitivity, mri.test1.specificity)
    assert m1.ppv == pytest.approx(0.04136, abs=1e-4)
    assert m1.tp == pytest.approx(12.75, rel=1e-12)
    assert 290.0 <= m1.fp <= 305.0

    losses_def = expected_loss_all_regimes(mri.prevalence, mri.test1, mri.test2, mri.costs, rho=mri.default_rho)
    assert optimal_regime(losses_def) == "never_test"

    high_risk_losses = expected_loss_all_regimes(0.05, mri.test1, mri.test2, mri.costs, rho=mri.default_rho)
    assert optimal_regime(high_risk_losses) == "two_stage_confirm"


def test_export_screening_bundle_is_compact_strict_json_and_deterministic(tmp_path: Path) -> None:
    out1 = tmp_path / "screening_1.json"
    out2 = tmp_path / "screening_2.json"
    export_screening_bundle(out1, generated_utc="2026-12-19T00:00:00Z")
    export_screening_bundle(out2, generated_utc="2026-12-19T00:00:00Z")

    raw1 = out1.read_text(encoding="utf-8")
    raw2 = out2.read_text(encoding="utf-8")
    assert raw1 == raw2
    assert out1.stat().st_size < 51_200
    assert "decision_lab.core.evaluation" not in raw1

    data = json.loads(raw1, parse_constant=reject_non_finite)
    assert data["meta"]["generated_utc"] == "2026-12-19T00:00:00Z"
    assert len(data["presets"]) == 7

    # Default generated_utc emits ISO-8601 UTC ending with 'Z'
    out_live = tmp_path / "screening_live.json"
    export_screening_bundle(out_live)
    live_data = json.loads(out_live.read_text(encoding="utf-8"), parse_constant=reject_non_finite)
    assert live_data["meta"]["generated_utc"].endswith("Z")
