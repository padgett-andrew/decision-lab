"""Reusable decision-theoretic and probabilistic calibration helpers.

Designed to be shared across policy analysis, resource allocation, and
sequential decision-making studies without domain-specific coupling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

MAX_LOG_LOSS_EPS = 0.5


@dataclass(frozen=True)
class DecisionSummary:
    """Posterior summary of an outcome or net advantage relative to a baseline."""

    mean: float
    median: float
    ci_low: float
    ci_high: float
    prob_positive: float
    n_draws: int


def _validate_binary_score_inputs(y_true: ArrayLike, p_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Validate shapes, finiteness, and [0, 1] bounds for binary probabilistic scoring inputs."""
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(p_pred, dtype=float).ravel()
    if y.shape != p.shape or y.size == 0:
        raise ValueError("y_true and p_pred must be non-empty arrays of identical length")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(p))):
        raise ValueError("y_true and p_pred must contain only finite numbers")
    if not np.all((y >= 0.0) & (y <= 1.0)):
        raise ValueError("y_true values must lie in [0, 1]")
    if not np.all((p >= 0.0) & (p <= 1.0)):
        raise ValueError("p_pred probabilities must lie in [0, 1]")
    return y, p


def summarize_draws(draws: ArrayLike, *, ci: float = 0.90) -> DecisionSummary:
    """Summarize Monte Carlo or posterior draws with equal-tailed credible intervals."""
    if not (math.isfinite(ci) and 0.0 < ci < 1.0):
        raise ValueError(f"ci must be strictly between 0 and 1, got {ci}")
    arr = np.asarray(draws, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError("draws must contain at least one value")
    if not np.all(np.isfinite(arr)):
        raise ValueError("draws must contain only finite numbers")

    alpha = (1.0 - ci) / 2.0
    low, median, high = np.quantile(arr, [alpha, 0.5, 1.0 - alpha])
    return DecisionSummary(
        mean=float(np.mean(arr)),
        median=float(median),
        ci_low=float(low),
        ci_high=float(high),
        prob_positive=float(np.mean(arr > 0.0)),
        n_draws=int(arr.size),
    )


def expected_value_comparison(
    options: dict[str, ArrayLike],
    *,
    baseline: str,
    ci: float = 0.90,
) -> dict[str, DecisionSummary]:
    """Compare each candidate policy/action's posterior value draws against a baseline."""
    if not (math.isfinite(ci) and 0.0 < ci < 1.0):
        raise ValueError(f"ci must be strictly between 0 and 1, got {ci}")
    if baseline not in options:
        raise KeyError(f"Baseline option {baseline!r} not present in options")

    base_arr = np.asarray(options[baseline], dtype=float).ravel()
    if base_arr.size == 0:
        raise ValueError(f"Baseline option {baseline!r} must contain at least one value")
    if not np.all(np.isfinite(base_arr)):
        raise ValueError(f"Baseline option {baseline!r} must contain only finite numbers")

    results: dict[str, DecisionSummary] = {}
    for name, values in options.items():
        if name == baseline:
            continue
        arr = np.asarray(values, dtype=float).ravel()
        if arr.shape != base_arr.shape:
            raise ValueError(f"Option {name!r} draw shape {arr.shape} does not match baseline {base_arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Option {name!r} must contain only finite numbers")
        results[name] = summarize_draws(arr - base_arr, ci=ci)
    return results


def breakeven_probability(
    value_success: float,
    value_failure: float,
    value_alternative: float,
) -> float:
    """Compute breakeven success probability p* for a binary choice against an alternative.

    Solves p * value_success + (1 - p) * value_failure = value_alternative.
    Returns a probability clamped to [0.0, 1.0] if the alternative dominates or is dominated.
    """
    if not (math.isfinite(value_success) and math.isfinite(value_failure) and math.isfinite(value_alternative)):
        raise ValueError("breakeven_probability inputs must all be finite numbers")
    spread = value_success - value_failure
    if spread <= 0.0:
        raise ValueError("value_success must be strictly greater than value_failure")
    raw = (value_alternative - value_failure) / spread
    return float(np.clip(raw, 0.0, 1.0))


def brier_score(y_true: ArrayLike, p_pred: ArrayLike) -> float:
    """Mean squared error for binary probability forecasts (lower is better)."""
    y, p = _validate_binary_score_inputs(y_true, p_pred)
    return float(np.mean((p - y) ** 2))


def log_loss(y_true: ArrayLike, p_pred: ArrayLike, *, eps: float = 1e-15) -> float:
    """Binary cross-entropy / negative log-likelihood (lower is better)."""
    if not (math.isfinite(eps) and 0.0 < eps < MAX_LOG_LOSS_EPS):
        raise ValueError(f"eps must be strictly between 0 and 0.5, got {eps}")
    y, p_raw = _validate_binary_score_inputs(y_true, p_pred)
    p = np.clip(p_raw, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
