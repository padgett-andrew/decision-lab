"""Comprehensive offline unit tests for Study 02: Bayesian screening & asymmetric thresholds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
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


def test_diagnostic_metrics_boundary_and_validation() -> None:
    m0 = compute_diagnostic_metrics(0.0, 0.9, 0.9)
    assert m0.ppv == 0.0
    assert m0.npv == 1.0
    assert m0.fp_per_tp is None

    m1 = compute_diagnostic_metrics(1.0, 0.9, 0.9)
    assert m1.ppv == 1.0
    assert m1.npv == 0.0
    assert m1.fp_per_tp == 0.0

    with pytest.raises(ValueError, match="prevalence"):
        compute_diagnostic_metrics(-0.01, 0.9, 0.9)
    with pytest.raises(ValueError, match="sensitivity"):
        TestOperatingChars(sensitivity=1.0, specificity=0.9)
    with pytest.raises(ValueError, match="fp_cost"):
        CostStructure(fp_cost=0.0, fn_cost=10.0)


def test_bivariate_normal_quadrature_matches_scipy_multivariate_normal() -> None:
    """Plackett 32-point Gauss-Legendre integral matches scipy.stats.multivariate_normal.cdf."""
    cases = [
        (0.99, 0.98, 0.0),
        (0.99, 0.98, 0.25),
        (0.01, 0.005, 0.20),
        (0.01, 0.005, 0.50),
        (0.12, 0.59, 0.10),
        (0.12, 0.10, 0.35),
        (0.72, 0.93, 0.45),
    ]
    for p1, p2, rho in cases:
        got = bivariate_normal_joint_prob(p1, p2, rho)
        if rho == 0.0:
            expected = p1 * p2
        else:
            a, b = float(norm.ppf(p1)), float(norm.ppf(p2))
            expected = float(
                multivariate_normal.cdf([a, b], mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]])
            )
        assert got == pytest.approx(expected, abs=1e-7, rel=1e-6)


def test_regime_dominance_transitions_and_exact_intervals() -> None:
    preset = get_preset("rare_disease")
    p_test, p_star, p_treat = single_test_thresholds(preset.test1, preset.costs)
    assert p_star == pytest.approx(10.0 / 110.0, rel=1e-12)
    assert 0.0 < p_test < p_star < p_treat < 1.0

    # At very low prevalence never_test dominates; above p_treat (~0.904) always_intervene dominates
    low_losses = expected_loss_all_regimes(1e-5, preset.test1, preset.test2, preset.costs, rho=0.2)
    high_losses = expected_loss_all_regimes(0.95, preset.test1, preset.test2, preset.costs, rho=0.2)
    assert optimal_regime(low_losses) == "never_test"
    assert optimal_regime(high_losses) == "always_intervene"

    # At rare_disease benchmark p=0.001, single_test is strictly WORSE than never_test!
    bench_losses = expected_loss_all_regimes(
        preset.prevalence, preset.test1, preset.test2, preset.costs, rho=preset.default_rho
    )
    assert bench_losses["single_test"] > bench_losses["never_test"]
    assert bench_losses["two_stage_confirm"] < bench_losses["never_test"]

    # Exact piecewise intervals must cover [0, 1] contiguously and match pointwise argmin
    intervals = regime_map_intervals(preset.test1, preset.test2, preset.costs, rho=preset.default_rho)
    assert intervals[0].p_min == pytest.approx(0.0)
    assert intervals[-1].p_max == pytest.approx(1.0)
    for prev, nxt in zip(intervals, intervals[1:]):
        assert prev.p_max == pytest.approx(nxt.p_min)
        assert prev.regime != nxt.regime
    for iv in intervals:
        mid = 0.5 * (iv.p_min + iv.p_max)
        losses = expected_loss_all_regimes(
            mid, preset.test1, preset.test2, preset.costs, rho=preset.default_rho
        )
        assert optimal_regime(losses) == iv.regime

    # Prohibitively expensive Test 1 is dominated everywhere (p_test >= p_treat)
    expensive = TestOperatingChars(sensitivity=0.80, specificity=0.80, cost=50.0)
    pt_exp, _, ptr_exp = single_test_thresholds(expensive, preset.costs)
    assert pt_exp >= ptr_exp
    exp_intervals = regime_map_intervals(expensive, preset.test2, preset.costs, rho=0.0)
    assert all(iv.regime != "single_test" for iv in exp_intervals)


def test_correlated_error_rho_attenuates_two_stage_benefit() -> None:
    """Increasing rho in [0, 0.5] increases joint FPR, drops PPV2, and erodes Test 2 savings."""
    rhos = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    for preset_id in (
        "rare_disease",
        "psa_screening",
        "whole_body_mri",
        "payment_fraud",
        "ai_escalation",
    ):
        preset = get_preset(preset_id)
        fprs: list[float] = []
        ppvs: list[float] = []
        losses: list[float] = []
        savings: list[float] = []
        for rho in rhos:
            two = two_stage_effective_chars(preset.test1, preset.test2, rho=rho)
            m = compute_diagnostic_metrics(
                preset.prevalence, two.effective_sensitivity, two.effective_specificity
            )
            l_all = expected_loss_all_regimes(
                preset.prevalence, preset.test1, preset.test2, preset.costs, rho=rho
            )
            fprs.append(two.joint_fpr)
            ppvs.append(m.ppv)
            losses.append(l_all["two_stage_confirm"])
            savings.append(l_all["single_test"] - l_all["two_stage_confirm"])

        # Strict monotonicity in rho across [0, 0.5]
        assert all(a < b for a, b in zip(fprs, fprs[1:])), f"joint FPR not increasing for {preset_id}"
        assert all(a > b for a, b in zip(ppvs, ppvs[1:])), f"PPV2 not decreasing for {preset_id}"
        assert all(a < b for a, b in zip(losses, losses[1:])), f"L2 not increasing for {preset_id}"
        assert all(a > b for a, b in zip(savings, savings[1:])), (
            f"Test 2 savings not attenuated for {preset_id}"
        )


def test_binormal_calibration_proves_proper_scoring_and_cost_optimal_dominance() -> None:
    res1 = evaluate_binormal_calibration(BinormalScenario())
    res2 = evaluate_binormal_calibration(BinormalScenario())
    assert res1 == res2  # 100% deterministic

    scoring = {row["model"]: row for row in res1["probability_scoring"]}
    assert scoring["calibrated_bayes"]["brier_score"] < scoring["base_rate_only"]["brier_score"]
    assert scoring["calibrated_bayes"]["log_loss"] < scoring["base_rate_only"]["log_loss"]
    assert scoring["calibrated_bayes"]["brier_score"] < scoring["balanced_uncalibrated"]["brier_score"]
    assert scoring["calibrated_bayes"]["log_loss"] < scoring["balanced_uncalibrated"]["log_loss"]

    policies = {row["policy"]: row for row in res1["threshold_policies"]}
    # Cost-optimal beats every competing threshold on expected loss
    cost_loss = policies["cost_optimal"]["expected_loss_per_1000"]
    for other in ("accuracy_optimal", "f1_optimal", "youden_j", "never_intervene"):
        assert cost_loss < policies[other]["expected_loss_per_1000"]

    # Accuracy-maximizing gets higher raw accuracy yet destroys expected utility vs. cost-optimal
    assert policies["accuracy_optimal"]["accuracy"] > policies["cost_optimal"]["accuracy"]
    assert policies["cost_optimal"]["ev_gain_vs_accuracy_per_1000"]["mean"] > 0.0
    assert policies["cost_optimal"]["ev_gain_vs_accuracy_per_1000"]["prob_positive"] == 1.0

    # Youden's J under 1% prevalence is worse than doing nothing
    assert policies["youden_j"]["expected_loss_per_1000"] > policies["never_intervene"]["expected_loss_per_1000"]
    assert policies["youden_j"]["ev_gain_vs_never_per_1000"]["mean"] < 0.0


def test_presets_completeness_citations_and_mammography_contrast() -> None:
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

    # Same mammography screening modality: age 60-69 PPV jumps sharply vs. age 40-49
    m40 = get_preset("mammography_40s")
    m60 = get_preset("mammography_60s")
    d40 = compute_diagnostic_metrics(m40.prevalence, m40.test1.sensitivity, m40.test1.specificity)
    d60 = compute_diagnostic_metrics(m60.prevalence, m60.test1.sensitivity, m60.test1.specificity)
    assert m60.prevalence > 2.0 * m40.prevalence
    assert d60.ppv > 2.5 * d40.ppv

    # PSA single-stage screening has higher loss than never_test under overdiagnosis harm ratio
    psa = get_preset("psa_screening")
    psa_losses = expected_loss_all_regimes(psa.prevalence, psa.test1, psa.test2, psa.costs, rho=0.0)
    assert psa_losses["single_test"] > psa_losses["never_test"]
    assert psa_losses["two_stage_confirm"] < psa_losses["never_test"]


def test_whole_body_mri_preset_incidentaloma_harm_and_risk_flip() -> None:
    """Elective whole-body MRI loses to never_test at 1.5% base rate, then flips at high risk."""
    mri = get_preset("whole_body_mri")
    citation_ids = {c.id for c in mri.citations}
    assert {"kwee_kwee_2019", "zugni_2020", "gibson_bmj_2018", "acr_wbmri_2023"} <= citation_ids
    assert all(c.url and c.url.startswith("https://") for c in mri.citations)

    m1 = compute_diagnostic_metrics(
        mri.prevalence, mri.test1.sensitivity, mri.test1.specificity, cohort_size=1000.0
    )
    assert m1.ppv < 0.06
    assert m1.ppv == pytest.approx(0.04136, abs=1e-4)
    assert 290.0 <= m1.fp <= 305.0
    assert m1.tp == pytest.approx(12.75, rel=1e-12)

    # At asymptomatic baseline (p = 1.5%), both single-stage AND two-stage lose to never_test
    losses_indep = expected_loss_all_regimes(
        mri.prevalence, mri.test1, mri.test2, mri.costs, rho=0.0
    )
    losses_def = expected_loss_all_regimes(
        mri.prevalence, mri.test1, mri.test2, mri.costs, rho=mri.default_rho
    )
    assert optimal_regime(losses_indep) == "never_test"
    assert optimal_regime(losses_def) == "never_test"
    assert losses_def["single_test"] > losses_def["never_test"]
    assert losses_def["two_stage_confirm"] > losses_def["never_test"]

    # At elevated prior risk (e.g., 5% hereditary predisposition / symptomatic), two-stage flips optimal
    high_risk_losses = expected_loss_all_regimes(
        0.05, mri.test1, mri.test2, mri.costs, rho=mri.default_rho
    )
    assert optimal_regime(high_risk_losses) == "two_stage_confirm"
    assert high_risk_losses["two_stage_confirm"] < high_risk_losses["never_test"]


def test_export_screening_bundle_is_compact_strict_json_and_deterministic(tmp_path: Path) -> None:
    out1 = tmp_path / "screening_1.json"
    out2 = tmp_path / "screening_2.json"
    export_screening_bundle(out1)
    export_screening_bundle(out2)

    raw1 = out1.read_text(encoding="utf-8")
    raw2 = out2.read_text(encoding="utf-8")
    assert raw1 == raw2
    assert out1.stat().st_size < 51_200  # Strictly < 50 KB

    def _reject_non_finite(token: str) -> None:
        raise ValueError(f"Non-finite JSON constant: {token}")

    data = json.loads(raw1, parse_constant=_reject_non_finite)
    assert set(data.keys()) == {
        "meta",
        "presets",
        "prevalence_curves",
        "rho_attenuation",
        "binormal_calibration",
    }
    assert len(data["presets"]) == 7

    mri_bundle = next(p for p in data["presets"] if p["id"] == "whole_body_mri")
    assert mri_bundle["regimes"]["optimal_regime_default_rho"] == "never_test"
    assert mri_bundle["regimes"]["optimal_regime_independent"] == "never_test"

    citation_ids = {c["id"] for c in data["meta"]["citations"]}
    for cid in data["meta"]["methodology_citation_ids"]:
        assert cid in citation_ids
    for preset in data["presets"]:
        for cid in preset["citation_ids"]:
            assert cid in citation_ids

    n_prev = len(data["prevalence_curves"]["prevalence_grid"])
    assert n_prev >= 15
    assert np.all(np.diff(data["prevalence_curves"]["prevalence_grid"]) > 0.0)
    for preset in data["presets"]:
        pid = preset["id"]
        curves = data["prevalence_curves"]["by_preset"][pid]
        assert len(curves["ppv_single"]) == n_prev
        assert len(curves["optimal_regime"]) == n_prev
        att = data["rho_attenuation"]["by_preset"][pid]
        assert len(att["ppv"]) == len(data["rho_attenuation"]["rho_grid"])


def test_multi_study_import_isolation() -> None:
    """Studies must never import across sibling studies."""
    studies_root = Path(__file__).resolve().parents[1] / "src" / "decision_lab" / "studies"
    for py_file in (studies_root / "screening_thresholds").rglob("*.py"):
        assert "nfl_fourth_down" not in py_file.read_text(encoding="utf-8")
    for py_file in (studies_root / "nfl_fourth_down").rglob("*.py"):
        assert "screening_thresholds" not in py_file.read_text(encoding="utf-8")
