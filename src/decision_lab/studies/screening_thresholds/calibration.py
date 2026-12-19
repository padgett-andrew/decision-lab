"""Continuous binormal ROC/PR simulator comparing proper calibration vs. accuracy/F1 thresholds."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import norm

from decision_lab.core.evaluation import (
    DecisionSummary,
    brier_score,
    expected_value_comparison,
    log_loss,
)
from decision_lab.studies.screening_thresholds.models import CostStructure

MIN_AUC = 0.5
MAX_AUC = 0.999
MIN_SAMPLES = 500
MIN_BOOTSTRAP = 50


@dataclass(frozen=True)
class BinormalScenario:
    """Parameters of a symmetric binormal ROC screening score model."""

    prevalence: float = 0.01
    auc: float = 0.90
    fp_cost: float = 1.0
    fn_cost: float = 20.0
    n_samples: int = 20_000
    n_bootstrap: int = 400
    seed: int = 202602

    def __post_init__(self) -> None:
        if not (math.isfinite(self.prevalence) and 0.0 < self.prevalence < 1.0):
            raise ValueError(f"prevalence must be finite and in (0, 1), got {self.prevalence}")
        if not (math.isfinite(self.auc) and MIN_AUC < self.auc < MAX_AUC):
            raise ValueError(f"auc must be finite and in ({MIN_AUC}, {MAX_AUC}), got {self.auc}")
        if self.n_samples < MIN_SAMPLES:
            raise ValueError(f"n_samples must be >= {MIN_SAMPLES}, got {self.n_samples}")
        if self.n_bootstrap < MIN_BOOTSTRAP:
            raise ValueError(f"n_bootstrap must be >= {MIN_BOOTSTRAP}, got {self.n_bootstrap}")
        # Eagerly validate cost structure finiteness and positivity
        CostStructure(fp_cost=self.fp_cost, fn_cost=self.fn_cost)

    @property
    def mu(self) -> float:
        """Mean separation mu = sqrt(2) * Phi^-1(AUC) for equal-variance binormal scores."""
        return float(np.sqrt(2.0) * norm.ppf(self.auc))

    @property
    def costs(self) -> CostStructure:
        return CostStructure(fp_cost=self.fp_cost, fn_cost=self.fn_cost)


def bayes_posterior_from_score(scores: np.ndarray, *, prevalence: float, mu: float) -> np.ndarray:
    """Exact posterior P(D=1 | S=s) for S|D=0 ~ N(0, 1), S|D=1 ~ N(mu, 1)."""
    prior_logit = float(np.log(prevalence / (1.0 - prevalence)))
    llr = mu * scores - 0.5 * (mu**2)
    return np.asarray(expit(prior_logit + llr), dtype=float)


def score_threshold_from_prob(prob_threshold: float, *, prevalence: float, mu: float) -> float:
    """Invert q(s) = prob_threshold to obtain the score cutoff s*."""
    if not math.isfinite(prob_threshold):
        raise ValueError(f"prob_threshold must be finite, got {prob_threshold}")
    if prob_threshold <= 0.0:
        return float("-inf")
    if prob_threshold >= 1.0:
        return float("inf")
    prior_logit = float(np.log(prevalence / (1.0 - prevalence)))
    target_logit = float(np.log(prob_threshold / (1.0 - prob_threshold)))
    return float((target_logit - prior_logit + 0.5 * mu**2) / mu)


def _evaluate_binary_decisions(
    y: np.ndarray,
    preds: np.ndarray,
    costs: CostStructure,
) -> dict[str, float]:
    """Compute confusion-derived classification metrics and realized expected loss."""
    tp = float(np.sum((preds == 1) & (y == 1)))
    fp = float(np.sum((preds == 1) & (y == 0)))
    fn = float(np.sum((preds == 0) & (y == 1)))
    tn = float(np.sum((preds == 0) & (y == 0)))
    n = float(len(y))

    pos_total = tp + fn
    neg_total = tn + fp
    flagged = tp + fp

    se = tp / pos_total if pos_total > 0 else 0.0
    sp = tn / neg_total if neg_total > 0 else 1.0
    ppv = tp / flagged if flagged > 0 else 0.0
    acc = (tp + tn) / n
    f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0
    mean_loss = (fp * costs.fp_cost + fn * costs.fn_cost) / n

    return {
        "sensitivity": float(se),
        "specificity": float(sp),
        "ppv": float(ppv),
        "accuracy": float(acc),
        "f1": float(f1),
        "flag_rate": float(flagged / n),
        "expected_loss": float(mean_loss),
        "expected_loss_per_1000": float(1000.0 * mean_loss),
    }


def _per_case_utility(y: np.ndarray, preds: np.ndarray, costs: CostStructure) -> np.ndarray:
    """Return negative misclassification loss per observation for expected_value_comparison."""
    loss = np.where((preds == 1) & (y == 0), costs.fp_cost, 0.0)
    loss = np.where((preds == 0) & (y == 1), costs.fn_cost, loss)
    return -loss


def _summary_to_dict(summary: DecisionSummary) -> dict[str, float | int]:
    return {
        "mean": round(summary.mean, 5),
        "median": round(summary.median, 5),
        "ci_low": round(summary.ci_low, 5),
        "ci_high": round(summary.ci_high, 5),
        "prob_positive": round(summary.prob_positive, 4),
        "n_draws": summary.n_draws,
    }


def _score_probability_forecasts(
    y: np.ndarray,
    scores: np.ndarray,
    q_bayes: np.ndarray,
    cfg: BinormalScenario,
) -> list[dict[str, float | str]]:
    """Compare proper scoring rules across calibrated Bayes, constant prior, and balanced-sample forecasts."""
    q_base = np.full_like(q_bayes, cfg.prevalence)
    q_balanced = np.asarray(expit(cfg.mu * scores - 0.5 * cfg.mu**2), dtype=float)
    forecasts = [
        ("calibrated_bayes", "Calibrated Bayes Posterior", q_bayes),
        ("base_rate_only", "Constant Base-Rate Prior", q_base),
        ("balanced_uncalibrated", "Balanced-Sample Score (No Prior Shift)", q_balanced),
    ]
    return [
        {
            "model": key,
            "label": label,
            "brier_score": round(brier_score(y, probs), 6),
            "log_loss": round(log_loss(y, probs), 6),
            "mean_predicted": round(float(np.mean(probs)), 5),
            "observed_rate": round(float(np.mean(y)), 5),
        }
        for key, label, probs in forecasts
    ]


def _find_population_f1_optimal_threshold(*, prevalence: float, mu: float) -> float:
    """Compute the exact analytical population F1-maximizing posterior threshold for the binormal model.

    Maximizing analytical population F1(s) eliminates in-sample threshold overfitting and keeps the
    fixed-threshold paired bootstrap statistically valid alongside p*, 0.50, and Youden's J.
    """

    def neg_population_f1(score_cut: float) -> float:
        se = float(norm.sf(score_cut - mu))
        fpr = float(norm.sf(score_cut))
        tp = prevalence * se
        flagged = tp + (1.0 - prevalence) * fpr
        denom = prevalence + flagged
        if denom <= 0.0:
            return 0.0
        return -(2.0 * tp / denom)

    res = minimize_scalar(
        neg_population_f1,
        bounds=(-4.0, mu + 6.0),
        method="bounded",
        options={"xatol": 1e-8},
    )
    if not res.success:
        raise RuntimeError(f"Population F1 threshold optimization failed: {res.message}")
    best_score = float(res.x)
    return float(bayes_posterior_from_score(np.array([best_score]), prevalence=prevalence, mu=mu)[0])


def _evaluate_threshold_policies(
    y: np.ndarray,
    q_bayes: np.ndarray,
    policy_specs: list[tuple[str, str, float]],
    cfg: BinormalScenario,
) -> list[dict[str, Any]]:
    """Evaluate threshold policies with exact paired multinomial bootstrap credible intervals."""
    n = len(y)
    costs = cfg.costs
    policy_keys = [key for key, _, _ in policy_specs]
    util_cols: list[np.ndarray] = []
    policy_metrics: dict[str, dict[str, float]] = {}

    for key, _, pt in policy_specs:
        preds = (q_bayes >= pt).astype(int)
        policy_metrics[key] = _evaluate_binary_decisions(y, preds, costs)
        util_cols.append(_per_case_utility(y, preds, costs))

    util_mat = np.column_stack(util_cols)
    unique_rows, counts = np.unique(util_mat, axis=0, return_counts=True)
    probs = counts / float(n)
    boot_rng = np.random.default_rng(cfg.seed + 1)
    multi_counts = boot_rng.multinomial(n, probs, size=cfg.n_bootstrap)
    mean_utils = (multi_counts @ unique_rows) * (1000.0 / float(n))
    boot_draws = {key: mean_utils[:, idx] for idx, key in enumerate(policy_keys)}

    ev_vs_never = expected_value_comparison(boot_draws, baseline="never_intervene", ci=0.90)
    ev_vs_acc = expected_value_comparison(boot_draws, baseline="accuracy_optimal", ci=0.90)

    policies_out: list[dict[str, Any]] = []
    for key, label, pt in policy_specs:
        m = policy_metrics[key]
        clamped_pt = min(1.0, pt)
        s_cut = score_threshold_from_prob(clamped_pt, prevalence=cfg.prevalence, mu=cfg.mu)
        policies_out.append(
            {
                "policy": key,
                "label": label,
                "prob_threshold": round(clamped_pt, 5),
                "score_threshold": round(s_cut, 4) if np.isfinite(s_cut) else None,
                "sensitivity": round(m["sensitivity"], 4),
                "specificity": round(m["specificity"], 4),
                "ppv": round(m["ppv"], 4),
                "accuracy": round(m["accuracy"], 4),
                "f1": round(m["f1"], 4),
                "flag_rate": round(m["flag_rate"], 4),
                "expected_loss": round(m["expected_loss"], 5),
                "expected_loss_per_1000": round(m["expected_loss_per_1000"], 2),
                "ev_gain_vs_never_per_1000": (_summary_to_dict(ev_vs_never[key]) if key in ev_vs_never else None),
                "ev_gain_vs_accuracy_per_1000": (_summary_to_dict(ev_vs_acc[key]) if key in ev_vs_acc else None),
            }
        )
    return policies_out


def _build_threshold_sweep(
    y: np.ndarray,
    q_bayes: np.ndarray,
    costs: CostStructure,
    p_star: float,
    p_f1: float,
) -> dict[str, list[float]]:
    """Build compact 19-point columnar sweep over probability thresholds for charting."""
    sweep_pts = np.unique(
        np.round(np.concatenate([np.geomspace(0.002, 0.85, 16), np.array([p_star, p_f1, 0.50])]), 5)
    )
    sweep_cols: dict[str, list[float]] = {
        "prob_threshold": [],
        "sensitivity": [],
        "specificity": [],
        "ppv": [],
        "accuracy": [],
        "f1": [],
        "expected_loss_per_1000": [],
    }
    for pt in sweep_pts:
        m = _evaluate_binary_decisions(y, (q_bayes >= pt).astype(int), costs)
        sweep_cols["prob_threshold"].append(float(pt))
        sweep_cols["sensitivity"].append(round(m["sensitivity"], 4))
        sweep_cols["specificity"].append(round(m["specificity"], 4))
        sweep_cols["ppv"].append(round(m["ppv"], 4))
        sweep_cols["accuracy"].append(round(m["accuracy"], 4))
        sweep_cols["f1"].append(round(m["f1"], 4))
        sweep_cols["expected_loss_per_1000"].append(round(m["expected_loss_per_1000"], 2))
    return sweep_cols


def evaluate_binormal_calibration(scenario: BinormalScenario | None = None) -> dict[str, Any]:
    """Simulate an i.i.d. binormal screening cohort and compare calibration & operating thresholds."""
    cfg = scenario or BinormalScenario()
    costs = cfg.costs
    mu = cfg.mu
    p_star = costs.decision_threshold

    rng = np.random.default_rng(cfg.seed)
    n_pos = int(np.clip(rng.binomial(cfg.n_samples, cfg.prevalence), 1, cfg.n_samples - 1))
    n_neg = cfg.n_samples - n_pos
    y = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])
    scores = np.concatenate([rng.normal(mu, 1.0, size=n_pos), rng.normal(0.0, 1.0, size=n_neg)])

    q_bayes = bayes_posterior_from_score(scores, prevalence=cfg.prevalence, mu=mu)
    prob_scoring = _score_probability_forecasts(y, scores, q_bayes, cfg)

    p_f1 = _find_population_f1_optimal_threshold(prevalence=cfg.prevalence, mu=mu)
    p_youden = float(bayes_posterior_from_score(np.array([0.5 * mu]), prevalence=cfg.prevalence, mu=mu)[0])
    policy_specs: list[tuple[str, str, float]] = [
        ("cost_optimal", "Bayes Cost-Optimal (q >= p*)", p_star),
        ("accuracy_optimal", "Accuracy-Maximizing (q >= 0.50)", 0.50),
        ("f1_optimal", "F1-Maximizing Threshold", p_f1),
        ("youden_j", "Youden's J (Se + Sp - 1)", p_youden),
        ("never_intervene", "Never Intervene (Baseline)", 1.01),
    ]

    return {
        "scenario": {
            "prevalence": cfg.prevalence,
            "auc": cfg.auc,
            "mu": round(mu, 4),
            "fp_cost": cfg.fp_cost,
            "fn_cost": cfg.fn_cost,
            "p_star": round(p_star, 6),
            "n_samples": cfg.n_samples,
            "n_bootstrap": cfg.n_bootstrap,
            "seed": cfg.seed,
        },
        "probability_scoring": prob_scoring,
        "threshold_policies": _evaluate_threshold_policies(y, q_bayes, policy_specs, cfg),
        "threshold_sweep": _build_threshold_sweep(y, q_bayes, costs, p_star, p_f1),
    }
