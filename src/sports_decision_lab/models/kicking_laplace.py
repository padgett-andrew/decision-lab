"""Empirical-Bayes Laplace approximation, calibration, and selection diagnostics for kicking."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit


def _fit_laplace_given_tau(
    X: np.ndarray,
    y: np.ndarray,
    kicker_idx: np.ndarray,
    n_kickers: int,
    tau: float,
    beta_prior_sd: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Find MAP estimate (beta, theta), Hessian, and Laplace log marginal likelihood for a fixed tau."""
    p = X.shape[1]
    n_params = p + n_kickers
    inv_tau2 = 1.0 / (tau**2)
    inv_beta2 = 1.0 / (beta_prior_sd**2)

    # Prior precision vector (unpenalized intercept)
    prior_prec = np.zeros(n_params, dtype=float)
    prior_prec[1:p] = inv_beta2
    prior_prec[p:] = inv_tau2

    def neg_log_post_and_grad(phi: np.ndarray) -> tuple[float, np.ndarray]:
        beta = phi[:p]
        theta = phi[p:]
        eta = X @ beta + theta[kicker_idx]
        # Stable log(1 + exp(eta))
        log1pexp = np.logaddexp(0.0, eta)
        nll = float(np.sum(log1pexp - y * eta))
        penalty = 0.5 * float(np.sum(prior_prec * (phi**2)))

        prob = expit(eta)
        resid = prob - y
        grad_beta = X.T @ resid + prior_prec[:p] * beta
        grad_theta = np.bincount(kicker_idx, weights=resid, minlength=n_kickers) + inv_tau2 * theta
        return nll + penalty, np.concatenate([grad_beta, grad_theta])

    init = np.zeros(n_params, dtype=float)
    res = minimize(
        neg_log_post_and_grad,
        init,
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-8, "ftol": 1e-12, "maxiter": 400},
    )
    phi_hat = res.x
    beta_hat = phi_hat[:p]
    theta_hat = phi_hat[p:]
    eta_hat = X @ beta_hat + theta_hat[kicker_idx]
    prob_hat = expit(eta_hat)
    w = prob_hat * (1.0 - prob_hat)

    # Exact Hessian H = [X^T W X + P_b, X^T W Z; Z^T W X, diag(Z^T W Z) + P_t]
    H = np.zeros((n_params, n_params), dtype=float)
    Xw = X * w[:, None]
    H[:p, :p] = X.T @ Xw + np.diag(prior_prec[:p])

    # Cross block X^T W Z (p x K)
    for j in range(p):
        H[j, p:] = np.bincount(kicker_idx, weights=Xw[:, j], minlength=n_kickers)
    H[p:, :p] = H[:p, p:].T

    # Diagonal kicker block
    k_weights = np.bincount(kicker_idx, weights=w, minlength=n_kickers)
    H[p:, p:] = np.diag(k_weights + inv_tau2)

    sign, logdet_H = np.linalg.slogdet(H)
    if sign <= 0:
        raise RuntimeError("Non-positive-definite Hessian in Laplace approximation.")

    log_post_at_map = -float(res.fun)
    # Laplace approximation to log marginal likelihood (up to additive constant independent of tau)
    log_marg_lik = log_post_at_map - 0.5 * logdet_H - n_kickers * np.log(tau)
    return beta_hat, theta_hat, H, float(log_marg_lik)


def _compute_calibration_bins(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8
) -> list[dict[str, float]]:
    """Compute quantile calibration bins for reliability diagram."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(y_prob, quantiles))
    bins: list[dict[str, float]] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= lo) & (y_prob <= hi if hi == edges[-1] else y_prob < hi)
        if mask.sum() == 0:
            continue
        bins.append(
            {
                "pred_mean": round(float(np.mean(y_prob[mask])), 4),
                "obs_rate": round(float(np.mean(y_true[mask])), 4),
                "n": int(mask.sum()),
            }
        )
    return bins


def _compute_selection_diagnostics(
    fourth_downs: pd.DataFrame, kicks: pd.DataFrame
) -> dict[str, float | list[dict]]:
    """Quantify coach attempt-selection bias on 4th downs in 52–63 yd FG range (opp 35–46)."""
    fd = fourth_downs[
        (fourth_downs["down"] == 4)
        & (fourth_downs["yardline_100"].between(35, 46))
        & (fourth_downs["play_type"].isin(["punt", "field_goal", "pass", "run"]))
    ].copy()
    fd["attempted_fg"] = (fd["play_type"] == "field_goal").astype(int)
    fd["fg_dist"] = fd["yardline_100"] + 17.0
    fd["is_eoh"] = (fd["half_seconds_remaining"].fillna(999) <= 25).astype(int)

    # Compare attempt rate in 57-61 yd range (opp 40-44) by dome vs outdoor warm vs outdoor cold
    long_fd = fd[(fd["yardline_100"].between(40, 44)) & (fd["is_eoh"] == 0)]

    def bucket_stats(sub: pd.DataFrame, label: str) -> dict:
        n = len(sub)
        n_fg = int(sub["attempted_fg"].sum())
        n_made = int(((sub["attempted_fg"] == 1) & (sub["field_goal_result"] == "made")).sum())
        return {
            "bucket": label,
            "fourth_downs": n,
            "fg_attempts": n_fg,
            "attempt_rate_pct": round(100.0 * n_fg / n, 1) if n else 0.0,
            "fg_make_rate_pct": round(100.0 * n_made / n_fg, 1) if n_fg else None,
        }

    buckets = [
        bucket_stats(long_fd[long_fd["is_outdoor"] == 0], "Dome / Closed Roof"),
        bucket_stats(
            long_fd[(long_fd["is_outdoor"] == 1) & (long_fd["temp_nfl_clean"] >= 50)],
            "Outdoor >= 50°F",
        ),
        bucket_stats(
            long_fd[(long_fd["is_outdoor"] == 1) & (long_fd["temp_nfl_clean"].between(36, 49))],
            "Outdoor 36–49°F",
        ),
        bucket_stats(
            long_fd[(long_fd["is_outdoor"] == 1) & (long_fd["temp_nfl_clean"] <= 35)],
            "Outdoor <= 35°F",
        ),
    ]

    # Share of 58+ yd <=35°F kicks that were end-of-half freebies
    cold_long = kicks[
        (kicks["is_outdoor"] == 1)
        & (kicks["eff_temp_f"] <= 35.0)
        & (kicks["kick_distance"] >= 58.0)
    ]
    eoh_share = (
        round(100.0 * float(cold_long["is_end_of_half"].mean()), 1) if len(cold_long) else 0.0
    )

    return {
        "range_label": "4th downs from opp 40–44 (57–61 yd FG range), non-end-of-half, 2016–2026",
        "attempt_rate_by_env": buckets,
        "cold_58plus_end_of_half_share_pct": eoh_share,
    }


__all__ = [
    "_fit_laplace_given_tau",
    "_compute_calibration_bins",
    "_compute_selection_diagnostics",
]
