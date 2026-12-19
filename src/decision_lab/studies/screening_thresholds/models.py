"""Exact Bayesian diagnostic evaluation, asymmetric-cost thresholds, and correlated two-stage testing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import norm

from decision_lab.core.evaluation import breakeven_probability

RegimeName = Literal["never_test", "always_intervene", "single_test", "two_stage_confirm"]

MAX_ABS_RHO = 0.95
NUMERICAL_EPS = 1e-12

# Precomputed 32-point Gauss-Legendre nodes/weights on [-1, 1] for deterministic Plackett integration
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(32)


@dataclass(frozen=True)
class TestOperatingChars:
    """Operating characteristics and per-administration cost of a binary diagnostic test."""

    __test__ = False

    sensitivity: float
    specificity: float
    cost: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.sensitivity) and 0.0 < self.sensitivity < 1.0):
            raise ValueError(f"sensitivity must be finite and in (0, 1), got {self.sensitivity}")
        if not (math.isfinite(self.specificity) and 0.0 < self.specificity < 1.0):
            raise ValueError(f"specificity must be finite and in (0, 1), got {self.specificity}")
        if not (math.isfinite(self.cost) and self.cost >= 0.0):
            raise ValueError(f"cost must be finite and non-negative, got {self.cost}")


@dataclass(frozen=True)
class CostStructure:
    """Asymmetric misclassification losses (zero-normalized for TP and TN)."""

    fp_cost: float
    fn_cost: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.fp_cost) and self.fp_cost > 0.0):
            raise ValueError(f"fp_cost must be finite and strictly positive, got {self.fp_cost}")
        if not (math.isfinite(self.fn_cost) and self.fn_cost > 0.0):
            raise ValueError(f"fn_cost must be finite and strictly positive, got {self.fn_cost}")

    @property
    def decision_threshold(self) -> float:
        """Exact posterior probability threshold p* = c_FP / (c_FP + c_FN)."""
        return breakeven_probability(
            value_success=self.fn_cost,
            value_failure=-self.fp_cost,
            value_alternative=0.0,
        )


@dataclass(frozen=True)
class DiagnosticMetrics:
    """Exact Bayesian posterior metrics and expected cohort counts for a test regime."""

    prevalence: float
    sensitivity: float
    specificity: float
    cohort_size: float
    tp: float
    fp: float
    fn: float
    tn: float
    flagged: float
    ppv: float
    npv: float
    fdr: float
    for_rate: float
    lr_pos: float
    lr_neg: float
    fp_per_tp: float | None


@dataclass(frozen=True)
class TwoStageOperatingChars:
    """Effective operating characteristics of serial confirmatory testing under correlation rho."""

    rho: float
    effective_sensitivity: float
    effective_specificity: float
    joint_fpr: float
    stage2_cond_se: float
    stage2_cond_fpr: float


@dataclass(frozen=True)
class RegimeInterval:
    """Exact prevalence interval [p_min, p_max] over which a regime minimizes expected loss."""

    regime: RegimeName
    p_min: float
    p_max: float


def _validate_prevalence(prevalence: float) -> float:
    if not (math.isfinite(prevalence) and 0.0 <= prevalence <= 1.0):
        raise ValueError(f"prevalence must be finite and in [0, 1], got {prevalence}")
    return float(prevalence)


def bivariate_normal_joint_prob(p1: float, p2: float, rho: float) -> float:
    """Compute P(Z1 <= Phi^-1(p1), Z2 <= Phi^-1(p2)) for standard bivariate normal with corr rho.

    Uses Plackett's identity integrated with 32-point Gauss-Legendre quadrature for exact,
    deterministic evaluation without Monte Carlo variance.
    """
    if not (math.isfinite(p1) and math.isfinite(p2) and math.isfinite(rho)):
        raise ValueError(f"p1, p2, and rho must all be finite, got ({p1}, {p2}, {rho})")
    if not (-MAX_ABS_RHO <= rho <= MAX_ABS_RHO):
        raise ValueError(f"rho must lie in [{-MAX_ABS_RHO}, {MAX_ABS_RHO}], got {rho}")
    if p1 <= 0.0 or p2 <= 0.0:
        return 0.0
    if p1 >= 1.0 or p2 >= 1.0:
        return float(np.clip(p2 if p1 >= 1.0 else p1, 0.0, 1.0))
    if rho == 0.0:
        return float(p1 * p2)

    a = float(norm.ppf(p1))
    b = float(norm.ppf(p2))
    if not (math.isfinite(a) and math.isfinite(b)):
        if a < 0.0 or b < 0.0:
            return 0.0
        return float(p2 if not math.isfinite(a) else p1)

    r = 0.5 * rho * (_GL_NODES + 1.0)
    one_minus_r2 = 1.0 - r * r
    exponent = -(a * a - 2.0 * r * a * b + b * b) / (2.0 * one_minus_r2)
    integrand = np.exp(exponent) / (2.0 * np.pi * np.sqrt(one_minus_r2))
    integral = 0.5 * rho * float(np.dot(_GL_WEIGHTS, integrand))
    lo = max(0.0, p1 + p2 - 1.0)
    hi = min(p1, p2)
    return float(np.clip(p1 * p2 + integral, lo, hi))


def compute_diagnostic_metrics(
    prevalence: float,
    sensitivity: float,
    specificity: float,
    *,
    cohort_size: float = 1000.0,
    fpr: float | None = None,
) -> DiagnosticMetrics:
    """Compute exact Bayes PPV, NPV, FDR, FOR, likelihood ratios, and cohort counts.

    Optional `fpr` avoids float64 catastrophic cancellation when `1.0 - effective_specificity`
    underflows for ultra-specific two-stage cascades.
    """
    p = _validate_prevalence(prevalence)
    if not (math.isfinite(sensitivity) and 0.0 <= sensitivity <= 1.0):
        raise ValueError(f"sensitivity must be finite and in [0, 1], got {sensitivity}")
    if not (math.isfinite(specificity) and 0.0 <= specificity <= 1.0):
        raise ValueError(f"specificity must be finite and in [0, 1], got {specificity}")
    if not (math.isfinite(cohort_size) and cohort_size > 0.0):
        raise ValueError(f"cohort_size must be finite and positive, got {cohort_size}")
    if fpr is not None and not (math.isfinite(fpr) and 0.0 <= fpr <= 1.0):
        raise ValueError(f"fpr must be finite and in [0, 1], got {fpr}")

    eff_fpr = (1.0 - float(specificity)) if fpr is None else float(fpr)
    eff_sp = float(specificity)

    p_tp = p * sensitivity
    p_fn = p * (1.0 - sensitivity)
    p_fp = (1.0 - p) * eff_fpr
    p_tn = (1.0 - p) * eff_sp

    p_pos = p_tp + p_fp
    p_neg = p_tn + p_fn

    ppv = (p_tp / p_pos) if p_pos > 0.0 else 0.0
    npv = (p_tn / p_neg) if p_neg > 0.0 else 1.0
    lr_pos = (sensitivity / eff_fpr) if eff_fpr > 0.0 else float("inf")
    lr_neg = ((1.0 - sensitivity) / eff_sp) if eff_sp > 0.0 else float("inf")
    fp_per_tp = (p_fp / p_tp) if p_tp > 0.0 else None

    return DiagnosticMetrics(
        prevalence=p,
        sensitivity=float(sensitivity),
        specificity=eff_sp,
        cohort_size=float(cohort_size),
        tp=float(cohort_size * p_tp),
        fp=float(cohort_size * p_fp),
        fn=float(cohort_size * p_fn),
        tn=float(cohort_size * p_tn),
        flagged=float(cohort_size * p_pos),
        ppv=float(ppv),
        npv=float(npv),
        fdr=float(1.0 - ppv),
        for_rate=float(1.0 - npv),
        lr_pos=float(lr_pos),
        lr_neg=float(lr_neg),
        fp_per_tp=float(fp_per_tp) if fp_per_tp is not None else None,
    )


def two_stage_effective_chars(
    test1: TestOperatingChars,
    test2: TestOperatingChars,
    rho: float = 0.0,
) -> TwoStageOperatingChars:
    """Compute effective Se and Sp of serial confirmatory testing (T1+ AND T2+) under Gaussian copula.

    Conditional on D=1, latent scores (Z1, Z2) have correlation rho; conditional on D=0, latent
    scores have correlation rho. Setting rho=0 recovers exact conditional independence:
    Se_joint = Se1 * Se2 and FPR_joint = (1 - Sp1) * (1 - Sp2).
    """
    if not (math.isfinite(rho) and 0.0 <= rho <= MAX_ABS_RHO):
        raise ValueError(f"rho must be finite and in [0, {MAX_ABS_RHO}], got {rho}")

    se_joint = bivariate_normal_joint_prob(test1.sensitivity, test2.sensitivity, rho)
    fpr1 = 1.0 - test1.specificity
    fpr2 = 1.0 - test2.specificity
    fpr_joint = bivariate_normal_joint_prob(fpr1, fpr2, rho)

    return TwoStageOperatingChars(
        rho=float(rho),
        effective_sensitivity=se_joint,
        effective_specificity=float(1.0 - fpr_joint),
        joint_fpr=fpr_joint,
        stage2_cond_se=float(se_joint / test1.sensitivity),
        stage2_cond_fpr=float(fpr_joint / fpr1),
    )


def expected_loss_all_regimes(
    prevalence: float,
    test1: TestOperatingChars,
    test2: TestOperatingChars,
    costs: CostStructure,
    *,
    rho: float = 0.0,
) -> dict[RegimeName, float]:
    """Compute exact expected loss per individual across all 4 decision regimes."""
    p = _validate_prevalence(prevalence)
    two = two_stage_effective_chars(test1, test2, rho=rho)

    loss_never = p * costs.fn_cost
    loss_always = (1.0 - p) * costs.fp_cost
    loss_single = (
        test1.cost
        + p * (1.0 - test1.sensitivity) * costs.fn_cost
        + (1.0 - p) * (1.0 - test1.specificity) * costs.fp_cost
    )
    stage1_pos_rate = p * test1.sensitivity + (1.0 - p) * (1.0 - test1.specificity)
    loss_two_stage = (
        test1.cost
        + stage1_pos_rate * test2.cost
        + p * (1.0 - two.effective_sensitivity) * costs.fn_cost
        + (1.0 - p) * two.joint_fpr * costs.fp_cost
    )
    return {
        "never_test": float(loss_never),
        "always_intervene": float(loss_always),
        "single_test": float(loss_single),
        "two_stage_confirm": float(loss_two_stage),
    }


def optimal_regime(losses: dict[RegimeName, float]) -> RegimeName:
    """Return the regime minimizing expected loss with deterministic tie-breaking."""
    order: tuple[RegimeName, ...] = (
        "never_test",
        "two_stage_confirm",
        "single_test",
        "always_intervene",
    )
    return min(order, key=lambda name: losses[name])


def single_test_thresholds(
    test1: TestOperatingChars,
    costs: CostStructure,
) -> tuple[float, float, float]:
    """Compute Pauker-Kassirer (1980) single-test boundaries: (p_test, p_star, p_treat).

    - Below p_test: never_test beats single_test.
    - Above p_treat: always_intervene beats single_test.
    - If p_test >= p_treat, single_test is dominated for every prevalence p in [0, 1].
    """
    fpr1 = 1.0 - test1.specificity
    p_star = costs.decision_threshold
    p_test = (test1.cost + fpr1 * costs.fp_cost) / (test1.sensitivity * costs.fn_cost + fpr1 * costs.fp_cost)
    p_treat = (test1.specificity * costs.fp_cost - test1.cost) / (
        (1.0 - test1.sensitivity) * costs.fn_cost + test1.specificity * costs.fp_cost
    )
    return (
        float(np.clip(p_test, 0.0, 1.0)),
        float(p_star),
        float(np.clip(p_treat, 0.0, 1.0)),
    )


def _deduplicate_cutpoints(raw_cuts: list[float]) -> list[float]:
    """Merge cutpoints within NUMERICAL_EPS while snapping endpoints strictly to [0.0, 1.0]."""
    ordered = sorted(raw_cuts)
    merged: list[float] = [0.0]
    for pt in ordered:
        if pt <= NUMERICAL_EPS or pt >= 1.0 - NUMERICAL_EPS:
            continue
        if pt - merged[-1] > NUMERICAL_EPS:
            merged.append(pt)
    merged.append(1.0)
    return merged


def regime_map_intervals(
    test1: TestOperatingChars,
    test2: TestOperatingChars,
    costs: CostStructure,
    *,
    rho: float = 0.0,
) -> list[RegimeInterval]:
    """Compute exact contiguous piecewise-linear dominance intervals over prevalence p in [0, 1]."""
    two = two_stage_effective_chars(test1, test2, rho=rho)
    fpr1 = 1.0 - test1.specificity

    # Each regime's expected loss is affine in p: L_r(p) = a_r + b_r * p
    lines: dict[RegimeName, tuple[float, float]] = {
        "never_test": (0.0, costs.fn_cost),
        "always_intervene": (costs.fp_cost, -costs.fp_cost),
        "single_test": (
            test1.cost + fpr1 * costs.fp_cost,
            (1.0 - test1.sensitivity) * costs.fn_cost - fpr1 * costs.fp_cost,
        ),
        "two_stage_confirm": (
            test1.cost + fpr1 * test2.cost + two.joint_fpr * costs.fp_cost,
            (test1.sensitivity + test1.specificity - 1.0) * test2.cost
            + (1.0 - two.effective_sensitivity) * costs.fn_cost
            - two.joint_fpr * costs.fp_cost,
        ),
    }

    names = list(lines.keys())
    raw_cuts: list[float] = [0.0, 1.0]
    for i in range(len(names)):
        a_i, b_i = lines[names[i]]
        for j in range(i + 1, len(names)):
            a_j, b_j = lines[names[j]]
            denom = b_i - b_j
            if abs(denom) > NUMERICAL_EPS:
                p_cross = (a_j - a_i) / denom
                if 0.0 < p_cross < 1.0:
                    raw_cuts.append(float(p_cross))

    cuts = _deduplicate_cutpoints(raw_cuts)
    intervals: list[RegimeInterval] = []
    for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
        mid = 0.5 * (lo + hi)
        mid_losses: dict[RegimeName, float] = {name: a + b * mid for name, (a, b) in lines.items()}
        winner = optimal_regime(mid_losses)
        if intervals and intervals[-1].regime == winner:
            intervals[-1] = RegimeInterval(regime=winner, p_min=intervals[-1].p_min, p_max=hi)
        else:
            intervals.append(RegimeInterval(regime=winner, p_min=lo, p_max=hi))
    return intervals
