"""Empirical-Bayes Laplace approximation, calibration, and selection diagnostics for kicking."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

FOURTH_DOWN = 4
END_OF_HALF_SECONDS = 25
WARM_OUTDOOR_TEMP_F = 50.0
COLD_OUTDOOR_TEMP_F = 35.0
LONG_COLD_KICK_YARDS = 58.0
TAU_MIN_BOUND = 0.05
TAU_MAX_BOUND = 0.80
LAPLACE_MAX_ITER = 2000
DEFAULT_BETA_PRIOR_SD = 5.0

_GH_RAW_NODES, _GH_RAW_WEIGHTS = np.polynomial.hermite.hermgauss(11)
_GH_Z_NODES = np.sqrt(2.0) * _GH_RAW_NODES
_GH_WEIGHTS = _GH_RAW_WEIGHTS / np.sqrt(np.pi)


@dataclass(frozen=True)
class _LaplaceProblem:
    """Immutable design inputs for Empirical-Bayes Laplace MAP estimation."""

    X: np.ndarray
    y: np.ndarray
    kicker_idx: np.ndarray
    n_kickers: int
    beta_prior_sd: float = DEFAULT_BETA_PRIOR_SD


@dataclass(frozen=True)
class _LaplaceFit:
    """Fitted Laplace MAP estimate, SPD covariance, log marginal likelihood, and kicker SD."""

    beta: np.ndarray
    theta: np.ndarray
    cov: np.ndarray
    log_ml: float
    tau: float


def _invert_spd_symmetric(H: np.ndarray) -> np.ndarray:
    """Invert a symmetric positive-definite Hessian via Cholesky and enforce exact symmetry."""
    H_sym = 0.5 * (H + H.T)
    factor = cho_factor(H_sym, lower=True, check_finite=True)
    cov = cho_solve(factor, np.eye(H_sym.shape[0], dtype=float), check_finite=True)
    return np.asarray(0.5 * (cov + cov.T), dtype=float)


def _expected_expit_normal_vec(eta_mean: np.ndarray, eta_var: np.ndarray) -> np.ndarray:
    """Compute E[expit(eta)] for eta ~ Normal(eta_mean, eta_var) via 11-point Gauss-Hermite quadrature."""
    sd = np.sqrt(np.maximum(0.0, eta_var))
    probs = expit(eta_mean[:, None] + sd[:, None] * _GH_Z_NODES[None, :]) @ _GH_WEIGHTS
    return np.asarray(probs, dtype=float)


def _fit_fixed_logistic(
    X: np.ndarray,
    y: np.ndarray,
    beta_prior_sd: float = DEFAULT_BETA_PRIOR_SD,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit weakly regularized fixed-effects logistic regression (MAP + exact Hessian)."""
    p = X.shape[1]
    prior_prec = np.zeros(p, dtype=float)
    prior_prec[1:] = 1.0 / (beta_prior_sd**2)

    def neg_log_post_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = X @ beta
        nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        penalty = 0.5 * float(np.sum(prior_prec * (beta**2)))
        grad = X.T @ (expit(eta) - y) + prior_prec * beta
        return nll + penalty, np.asarray(grad, dtype=float)

    res = minimize(
        neg_log_post_and_grad,
        np.zeros(p, dtype=float),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-8, "ftol": 1e-12, "maxiter": LAPLACE_MAX_ITER},
    )
    if not res.success:
        raise RuntimeError(f"Fixed-effects logistic optimization failed: {res.message}")

    beta_hat = np.asarray(res.x, dtype=float)
    prob_hat = expit(X @ beta_hat)
    w = prob_hat * (1.0 - prob_hat)
    H = X.T @ (X * w[:, None]) + np.diag(prior_prec)
    return beta_hat, np.asarray(0.5 * (H + H.T), dtype=float)


def _solve_laplace_map(
    problem: _LaplaceProblem,
    tau: float,
    *,
    init_phi: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Find MAP estimate (beta, theta), Hessian, and Laplace log marginal likelihood for a fixed tau."""
    X = problem.X
    y = problem.y
    kicker_idx = problem.kicker_idx
    n_kickers = problem.n_kickers
    p = X.shape[1]
    n_params = p + n_kickers
    inv_tau2 = 1.0 / (tau**2)
    inv_beta2 = 1.0 / (problem.beta_prior_sd**2)

    # Prior precision vector (unpenalized intercept)
    prior_prec = np.zeros(n_params, dtype=float)
    prior_prec[1:p] = inv_beta2
    prior_prec[p:] = inv_tau2

    def neg_log_post_and_grad(phi: np.ndarray) -> tuple[float, np.ndarray]:
        beta = phi[:p]
        theta = phi[p:]
        eta = X @ beta + theta[kicker_idx]
        log1pexp = np.logaddexp(0.0, eta)
        nll = float(np.sum(log1pexp - y * eta))
        penalty = 0.5 * float(np.sum(prior_prec * (phi**2)))

        prob = expit(eta)
        resid = prob - y
        grad_beta = X.T @ resid + prior_prec[:p] * beta
        grad_theta = np.bincount(kicker_idx, weights=resid, minlength=n_kickers) + inv_tau2 * theta
        return nll + penalty, np.concatenate([grad_beta, grad_theta])

    init = np.zeros(n_params, dtype=float) if init_phi is None else np.asarray(init_phi, dtype=float)
    res = minimize(
        neg_log_post_and_grad,
        init,
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-8, "ftol": 1e-12, "maxiter": LAPLACE_MAX_ITER},
    )
    if not res.success:
        raise RuntimeError(f"Laplace MAP optimization failed for tau={tau:.4f}: {res.message}")

    phi_hat = np.asarray(res.x, dtype=float)
    beta_hat = phi_hat[:p]
    theta_hat = phi_hat[p:]
    eta_hat = X @ beta_hat + theta_hat[kicker_idx]
    prob_hat = expit(eta_hat)
    w = prob_hat * (1.0 - prob_hat)

    # Exact Hessian H = [X^T W X + P_b, X^T W Z; Z^T W X, diag(Z^T W Z) + P_t]
    H = np.zeros((n_params, n_params), dtype=float)
    Xw = X * w[:, None]
    H[:p, :p] = X.T @ Xw + np.diag(prior_prec[:p])

    for j in range(p):
        H[j, p:] = np.bincount(kicker_idx, weights=Xw[:, j], minlength=n_kickers)
    H[p:, :p] = H[:p, p:].T

    k_weights = np.bincount(kicker_idx, weights=w, minlength=n_kickers)
    H[p:, p:] = np.diag(k_weights + inv_tau2)
    H = 0.5 * (H + H.T)

    sign, logdet_H = np.linalg.slogdet(H)
    if sign <= 0:
        raise RuntimeError("Non-positive-definite Hessian in Laplace approximation.")

    log_post_at_map = -float(res.fun)
    log_marg_lik = log_post_at_map - 0.5 * logdet_H - n_kickers * np.log(tau)
    return beta_hat, theta_hat, H, float(log_marg_lik)


def _fit_laplace_given_tau(
    X: np.ndarray,
    y: np.ndarray,
    kicker_idx: np.ndarray,
    n_kickers: int,
    tau: float,
    beta_prior_sd: float = DEFAULT_BETA_PRIOR_SD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Find MAP estimate (beta, theta), Hessian, and Laplace log marginal likelihood for a fixed tau."""
    return _solve_laplace_map(_LaplaceProblem(X, y, kicker_idx, n_kickers, beta_prior_sd), tau)


def _compute_calibration_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8) -> list[dict[str, float]]:
    """Compute quantile calibration bins for reliability diagram."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(y_prob, quantiles))
    bins: list[dict[str, float]] = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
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


def _bucket_stats(sub: pd.DataFrame, label: str) -> dict[str, Any]:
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


def _compute_selection_diagnostics(fourth_downs: pd.DataFrame, kicks: pd.DataFrame) -> dict[str, Any]:
    """Quantify coach attempt-selection bias on 4th downs in 52–63 yd FG range (opp 35–46)."""
    fd = fourth_downs[
        (fourth_downs["down"] == FOURTH_DOWN)
        & (fourth_downs["yardline_100"].between(35, 46))
        & (fourth_downs["play_type"].isin(["punt", "field_goal", "pass", "run"]))
    ].copy()
    fd["attempted_fg"] = (fd["play_type"] == "field_goal").astype(int)
    fd["fg_dist"] = fd["yardline_100"] + 17.0
    fd["is_eoh"] = (fd["half_seconds_remaining"].fillna(999) <= END_OF_HALF_SECONDS).astype(int)

    long_fd = fd[(fd["yardline_100"].between(40, 44)) & (fd["is_eoh"] == 0)]
    outdoor = long_fd["is_outdoor"] == 1
    temp = long_fd["temp_nfl_clean"]

    buckets = [
        _bucket_stats(long_fd[long_fd["is_outdoor"] == 0], "Dome / Closed Roof"),
        _bucket_stats(long_fd[outdoor & (temp >= WARM_OUTDOOR_TEMP_F)], "Outdoor >= 50°F"),
        _bucket_stats(
            long_fd[outdoor & (temp > COLD_OUTDOOR_TEMP_F) & (temp < WARM_OUTDOOR_TEMP_F)],
            "Outdoor 36–49°F",
        ),
        _bucket_stats(long_fd[outdoor & (temp <= COLD_OUTDOOR_TEMP_F)], "Outdoor <= 35°F"),
    ]
    missing_temp = long_fd[outdoor & temp.isna()]
    if not missing_temp.empty:
        buckets.append(_bucket_stats(missing_temp, "Outdoor (Unknown Temp)"))

    cold_long = kicks[
        (kicks["is_outdoor"] == 1)
        & (kicks["eff_temp_f"] <= COLD_OUTDOOR_TEMP_F)
        & (kicks["kick_distance"] >= LONG_COLD_KICK_YARDS)
    ]
    eoh_share = round(100.0 * float(cold_long["is_end_of_half"].mean()), 1) if len(cold_long) else 0.0

    return {
        "range_label": "4th downs from opp 40–44 (57–61 yd FG range), non-end-of-half, 2016–2026",
        "attempt_rate_by_env": buckets,
        "cold_58plus_end_of_half_share_pct": eoh_share,
    }


def _select_optimal_tau(
    X: np.ndarray,
    y: np.ndarray,
    k_idx: np.ndarray,
    n_kickers: int,
    tau_grid: np.ndarray,
) -> _LaplaceFit:
    """Grid-search + bounded scalar refinement for Empirical-Bayes kicker SD `tau`."""
    problem = _LaplaceProblem(X, y, k_idx, n_kickers)
    grid_fits: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = []
    warm_phi: np.ndarray | None = None
    for t in tau_grid:
        tau_val = float(t)
        beta_t, theta_t, H_t, log_ml_t = _solve_laplace_map(problem, tau_val, init_phi=warm_phi)
        warm_phi = np.concatenate([beta_t, theta_t])
        grid_fits.append((beta_t, theta_t, H_t, log_ml_t, tau_val))

    best_idx = max(range(len(grid_fits)), key=lambda i: grid_fits[i][3])
    best_fit = grid_fits[best_idx]
    best_phi = np.concatenate([best_fit[0], best_fit[1]])

    step = float(tau_grid[1] - tau_grid[0]) if len(tau_grid) > 1 else 0.05
    lo = max(TAU_MIN_BOUND, best_fit[4] - step)
    hi = min(TAU_MAX_BOUND, best_fit[4] + step)

    opt = minimize_scalar(
        lambda t: -_solve_laplace_map(problem, float(t), init_phi=best_phi)[3],
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-3, "maxiter": 15},
    )
    if opt.success:
        refined_tau = float(opt.x)
        refined_fit = (*_solve_laplace_map(problem, refined_tau, init_phi=best_phi), refined_tau)
        if refined_fit[3] > best_fit[3]:
            best_fit = refined_fit

    beta_hat, theta_hat, H_hat, log_ml, tau_hat = best_fit
    if tau_hat <= TAU_MIN_BOUND + 1e-3 or tau_hat >= TAU_MAX_BOUND - 1e-3:
        warnings.warn(
            f"Empirical-Bayes tau={tau_hat:.4f} hit search boundary [{TAU_MIN_BOUND}, {TAU_MAX_BOUND}].",
            RuntimeWarning,
            stacklevel=2,
        )
    return _LaplaceFit(
        beta=beta_hat,
        theta=theta_hat,
        cov=_invert_spd_symmetric(H_hat),
        log_ml=log_ml,
        tau=tau_hat,
    )


def _posterior_predictive_probs(
    X_te: np.ndarray,
    kicker_keys: pd.Series,
    tr_k2i: dict[str, int],
    fit: _LaplaceFit,
) -> np.ndarray:
    """Compute Laplace posterior-predictive P(make) integrating fixed + kicker/prior uncertainty."""
    p_fixed = len(fit.beta)
    cov_bb = fit.cov[:p_fixed, :p_fixed]
    fixed_var = np.einsum("ij,jk,ik->i", X_te, cov_bb, X_te)

    theta_te = np.zeros(len(X_te), dtype=float)
    extra_var = np.zeros(len(X_te), dtype=float)
    for idx, key in enumerate(kicker_keys):
        k_pos = tr_k2i.get(str(key))
        if k_pos is not None:
            theta_te[idx] = float(fit.theta[k_pos])
            cov_bt = fit.cov[:p_fixed, p_fixed + k_pos]
            var_tt = float(fit.cov[p_fixed + k_pos, p_fixed + k_pos])
            extra_var[idx] = 2.0 * float(X_te[idx] @ cov_bt) + var_tt
        else:
            extra_var[idx] = fit.tau**2

    eta_mean = X_te @ fit.beta + theta_te
    eta_var = np.maximum(1e-12, fixed_var + extra_var)
    return _expected_expit_normal_vec(eta_mean, eta_var)


__all__ = [
    "_LaplaceFit",
    "_compute_calibration_bins",
    "_compute_selection_diagnostics",
    "_expected_expit_normal_vec",
    "_fit_fixed_logistic",
    "_fit_laplace_given_tau",
    "_invert_spd_symmetric",
    "_posterior_predictive_probs",
    "_select_optimal_tau",
]
