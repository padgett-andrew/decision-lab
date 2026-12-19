"""Unit tests for domain-agnostic decision and policy evaluation primitives."""

from __future__ import annotations

import numpy as np
import pytest

from decision_lab.core import (
    breakeven_probability,
    brier_score,
    expected_value_comparison,
    log_loss,
    summarize_draws,
)


def test_summarize_draws_computes_ci_and_prob_positive() -> None:
    draws = np.linspace(-1.0, 3.0, 401)
    summary = summarize_draws(draws, ci=0.90)
    assert summary.n_draws == 401
    assert summary.mean == pytest.approx(1.0)
    assert summary.median == pytest.approx(1.0)
    assert summary.ci_low == pytest.approx(-0.8)
    assert summary.ci_high == pytest.approx(2.8)
    assert summary.prob_positive == pytest.approx(300 / 401)


def test_summarize_draws_validates_inputs() -> None:
    for bad_ci in (0.0, 1.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="ci"):
            summarize_draws([1.0, 2.0], ci=bad_ci)
    with pytest.raises(ValueError, match="at least one"):
        summarize_draws([])
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            summarize_draws([1.0, bad_val])


def test_expected_value_comparison_against_baseline() -> None:
    rng = np.random.default_rng(42)
    baseline = rng.normal(10.0, 1.0, size=500)
    policy_a = baseline + 1.5
    policy_b = baseline - 0.5

    results = expected_value_comparison(
        {"status_quo": baseline, "policy_a": policy_a, "policy_b": policy_b},
        baseline="status_quo",
        ci=0.90,
    )
    assert set(results.keys()) == {"policy_a", "policy_b"}
    assert results["policy_a"].mean == pytest.approx(1.5)
    assert results["policy_a"].prob_positive == 1.0
    assert results["policy_b"].mean == pytest.approx(-0.5)
    assert results["policy_b"].prob_positive == 0.0


def test_expected_value_comparison_rejects_bad_inputs() -> None:
    with pytest.raises(KeyError):
        expected_value_comparison({"a": [1.0, 2.0]}, baseline="missing")
    with pytest.raises(ValueError, match="shape"):
        expected_value_comparison({"a": [1.0, 2.0], "b": [1.0]}, baseline="a")
    with pytest.raises(ValueError, match="at least one"):
        expected_value_comparison({"a": []}, baseline="a")
    with pytest.raises(ValueError, match="finite"):
        expected_value_comparison({"a": [1.0, float("nan")]}, baseline="a")
    with pytest.raises(ValueError, match="finite"):
        expected_value_comparison({"a": [1.0, 2.0], "b": [1.0, float("inf")]}, baseline="a")
    with pytest.raises(ValueError, match="ci"):
        expected_value_comparison({"a": [1.0, 2.0]}, baseline="a", ci=float("nan"))


def test_breakeven_probability_exact_clamped_and_guards() -> None:
    # p * 0.8 + (1 - p) * 0.3 = 0.55 => p = 0.5
    assert breakeven_probability(0.8, 0.3, 0.55) == pytest.approx(0.5)
    # Alternative dominates even success -> clamped at 1.0
    assert breakeven_probability(0.8, 0.3, 0.95) == 1.0
    # Alternative worse than failure -> clamped at 0.0
    assert breakeven_probability(0.8, 0.3, 0.1) == 0.0

    with pytest.raises(ValueError, match="strictly greater"):
        breakeven_probability(0.3, 0.5, 0.4)
    for args in (
        (float("nan"), 0.3, 0.5),
        (0.8, float("nan"), 0.5),
        (0.8, 0.3, float("nan")),
        (float("inf"), 0.3, 0.5),
        (0.8, float("-inf"), 0.5),
    ):
        with pytest.raises(ValueError, match="finite"):
            breakeven_probability(*args)


def test_proper_scoring_rules_and_input_guards() -> None:
    y = [1, 0, 1, 0]
    good = [0.9, 0.1, 0.8, 0.2]
    naive = [0.5, 0.5, 0.5, 0.5]

    assert brier_score(y, good) < brier_score(y, naive)
    assert brier_score(y, naive) == pytest.approx(0.25)
    assert log_loss(y, good) < log_loss(y, naive)
    assert log_loss(y, naive) == pytest.approx(np.log(2.0))

    with pytest.raises(ValueError, match="identical length"):
        brier_score([], [])
    with pytest.raises(ValueError, match="finite"):
        brier_score([1, 0], [0.5, float("nan")])
    with pytest.raises(ValueError, match="finite"):
        log_loss([1, 0], [0.5, float("inf")])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        brier_score([1, 0], [1.2, 0.1])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        log_loss([1, 0], [-0.1, 0.5])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        brier_score([2, 0], [0.5, 0.5])
    for bad_eps in (0.0, -1e-5, 0.5, 0.9, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="eps"):
            log_loss(y, good, eps=bad_eps)
