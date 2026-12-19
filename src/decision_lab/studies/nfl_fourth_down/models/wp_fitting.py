"""Pure statistical submodel fitting for Win Probability, Timeout Value, Punt, and 4th-Down models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from decision_lab.core.evaluation import brier_score, log_loss
from decision_lab.studies.nfl_fourth_down.config import MODERN_ERA_START, TRAIN_CUTOFF_SEASON
from decision_lab.studies.nfl_fourth_down.models.types import WpFeatureArrays
from decision_lab.studies.nfl_fourth_down.models.wp_features import build_wp_features_array

FOURTH_DOWN = 4
TOUCHBACK_YARDLINE_100 = 80.0
WP_LOGLOSS_EPS = 1e-6


def _df_to_wp_matrix(df: pd.DataFrame) -> np.ndarray:
    return build_wp_features_array(
        WpFeatureArrays(
            score_diff=df["score_differential"].to_numpy(dtype=float),
            gsr=df["game_seconds_remaining"].to_numpy(dtype=float),
            yardline_100=df["yardline_100"].to_numpy(dtype=float),
            posteam_spread=df["posteam_spread"].to_numpy(dtype=float),
            posteam_timeouts=df["posteam_timeouts_remaining"].to_numpy(dtype=float),
            defteam_timeouts=df["defteam_timeouts_remaining"].to_numpy(dtype=float),
            down=df["down"].to_numpy(dtype=float),
            ydstogo=df["ydstogo"].to_numpy(dtype=float),
            total_line=df["total_line"].to_numpy(dtype=float),
            half_seconds_remaining=df["half_seconds_remaining"].to_numpy(dtype=float),
        )
    )


def _fit_constrained_wp(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit L2-regularized logistic WP model with physically consistent non-negative timeout equity."""
    bounds: list[tuple[float | None, float | None]] = [(None, None)] * X.shape[1]
    bounds[7] = (0.02, None)  # timeout_diff_equity >= 0
    bounds[8] = (0.0, None)  # late_off_to_bonus >= 0

    def obj_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = X @ beta
        nll = float(np.mean(np.logaddexp(0.0, eta) - y * eta))
        reg = 1e-5 * float(np.sum(beta[1:] ** 2))
        p = expit(eta)
        grad = (X.T @ (p - y)) / len(y)
        grad[1:] += 2e-5 * beta[1:]
        return nll + reg, grad

    res = minimize(
        obj_and_grad,
        np.zeros(X.shape[1]),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 400},
    )
    if not res.success:
        raise RuntimeError(f"Constrained WP optimization failed to converge: {res.message}")
    return np.asarray(res.x, dtype=float)


def _fit_wp_submodel(
    plays: pd.DataFrame,
    train_cutoff_season: int = TRAIN_CUTOFF_SEASON,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit constrained outcome-based WP logistic model with walk-forward validation."""
    tr = plays[plays["season"] <= train_cutoff_season]
    te = plays[plays["season"] > train_cutoff_season]
    X_tr, y_tr = _df_to_wp_matrix(tr), tr["posteam_won"].to_numpy(dtype=float)
    X_te, y_te = _df_to_wp_matrix(te), te["posteam_won"].to_numpy(dtype=float)

    beta_tr = _fit_constrained_wp(X_tr, y_tr)
    p_te = expit(X_te @ beta_tr)
    te_vwp = te["vegas_wp"].to_numpy(dtype=float)
    valid_vwp = np.isfinite(te_vwp) & (te_vwp >= 0.0) & (te_vwp <= 1.0)
    if not np.any(valid_vwp):
        raise ValueError("Walk-forward test split contains no valid vegas_wp baseline rows")

    wp_val = {
        "test_plays": int(len(te)),
        "brier_model": round(float(brier_score(y_te, p_te)), 5),
        "brier_nflverse_vegas_wp": round(float(brier_score(y_te[valid_vwp], te_vwp[valid_vwp])), 5),
        "logloss_model": round(float(log_loss(y_te, p_te, eps=WP_LOGLOSS_EPS)), 5),
        "logloss_nflverse_vegas_wp": round(
            float(log_loss(y_te[valid_vwp], te_vwp[valid_vwp], eps=WP_LOGLOSS_EPS)), 5
        ),
    }

    X_all, y_all = _df_to_wp_matrix(plays), plays["posteam_won"].to_numpy(dtype=float)
    beta_full = _fit_constrained_wp(X_all, y_all)
    return beta_full, wp_val


def _fit_timeout_submodels(
    cf_df: pd.DataFrame,
    late_df: pd.DataFrame,
) -> tuple[np.ndarray, float]:
    """Fit close-finish reachability logistic model and late-Q4 empirical timeout value."""
    cf_clean = cf_df.dropna(subset=["sdiff", "gsr", "sp", "close_finish"])
    late_clean = late_df.dropna(subset=["sdiff", "yl", "gsr", "sp", "pto", "dto", "vegas_wp"])
    if cf_clean.empty:
        raise ValueError("close_finish_plays contains no valid non-NaN rows")
    if late_clean.empty:
        raise ValueError("late_q4_plays contains no valid non-NaN rows")

    sdiff_cf = cf_clean["sdiff"].to_numpy(dtype=float)
    abs_cf = np.abs(sdiff_cf)
    gsr_cf = cf_clean["gsr"].to_numpy(dtype=float)
    leader_sp = np.sign(sdiff_cf) * cf_clean["sp"].to_numpy(dtype=float)
    X_cf = np.column_stack(
        [
            np.ones(len(cf_clean)),
            abs_cf,
            gsr_cf / 1800.0,
            abs_cf / np.sqrt(np.maximum(60.0, gsr_cf - 200.0)),
            leader_sp / 10.0,
        ]
    )
    y_cf = cf_clean["close_finish"].to_numpy(dtype=float)

    def cf_obj(b: np.ndarray) -> tuple[float, np.ndarray]:
        eta = X_cf @ b
        nll = float(np.mean(np.logaddexp(0.0, eta) - y_cf * eta)) + 1e-5 * float(np.sum(b[1:] ** 2))
        p = expit(eta)
        g = (X_cf.T @ (p - y_cf)) / len(y_cf)
        g[1:] += 2e-5 * b[1:]
        return nll, g

    res_cf = minimize(
        cf_obj,
        np.zeros(5),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 400},
    )
    if not res_cf.success:
        raise RuntimeError(f"Close-finish logistic optimization failed to converge: {res_cf.message}")
    close_finish_beta = np.asarray(res_cf.x, dtype=float)

    X_late = np.column_stack(
        [
            np.ones(len(late_clean)),
            late_clean["sdiff"].to_numpy(dtype=float),
            late_clean["yl"].to_numpy(dtype=float),
            late_clean["gsr"].to_numpy(dtype=float),
            late_clean["sp"].to_numpy(dtype=float),
            late_clean["pto"].to_numpy(dtype=float),
            late_clean["dto"].to_numpy(dtype=float),
        ]
    )
    y_late = late_clean["vegas_wp"].to_numpy(dtype=float)
    late_ols, *_ = np.linalg.lstsq(X_late, y_late, rcond=None)
    late_to_value_wp = float(max(0.008, 0.5 * (late_ols[5] - late_ols[6])))
    return close_finish_beta, late_to_value_wp


def _build_punt_distributions(
    fourth_downs: pd.DataFrame,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Build empirical modern-era (2021+) net-punt landing distributions and true touchback flags."""
    punts = fourth_downs[
        (fourth_downs["season"] >= MODERN_ERA_START)
        & (fourth_downs["play_type"] == "punt")
        & (fourth_downs["kick_distance"].notna())
        & (fourth_downs["punt_blocked"].fillna(0) == 0)
        & (fourth_downs["yardline_100"].between(28, 82))
    ].copy()
    is_touchback = (punts["touchback"].fillna(0) == 1).to_numpy(dtype=bool)
    opp_yl = np.where(
        is_touchback,
        TOUCHBACK_YARDLINE_100,
        np.clip(
            100.0
            - (
                punts["yardline_100"].to_numpy(dtype=float)
                - punts["kick_distance"].to_numpy(dtype=float)
                + punts["return_yards"].fillna(0.0).to_numpy(dtype=float)
            ),
            1.0,
            99.0,
        ),
    )
    punts["opp_yl100"] = opp_yl
    punts["is_touchback"] = is_touchback

    punt_dists: dict[int, np.ndarray] = {}
    punt_tbs: dict[int, np.ndarray] = {}
    for yl, grp in punts.groupby("yardline_100"):
        punt_dists[int(yl)] = grp["opp_yl100"].to_numpy(dtype=float)
        punt_tbs[int(yl)] = grp["is_touchback"].to_numpy(dtype=bool)
    return punt_dists, punt_tbs


def _fit_conversion_submodel(
    fourth_downs: pd.DataFrame,
    train_cutoff_season: int = TRAIN_CUTOFF_SEASON,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit 4th-down conversion logistic model with Vegas-implied scoring & walk-forward check."""
    goes = fourth_downs[
        (fourth_downs["down"] == FOURTH_DOWN)
        & (fourth_downs["play_type"].isin(["pass", "run"]))
        & (fourth_downs["first_down"].notna())
        & (fourth_downs["ydstogo"].between(1, 25))
    ].copy()
    go_sp = np.where(
        goes["posteam"] == goes["home_team"],
        goes["spread_line"].fillna(0.0).to_numpy(dtype=float),
        -goes["spread_line"].fillna(0.0).to_numpy(dtype=float),
    )
    go_tot = (
        goes["total_line"].fillna(45.0).to_numpy(dtype=float)
        if "total_line" in goes.columns
        else np.full(len(goes), 45.0, dtype=float)
    )
    implied_pos_pts = 0.5 * (go_tot + go_sp)

    X_go_base = np.column_stack(
        [
            np.ones(len(goes)),
            goes["ydstogo"].to_numpy(dtype=float),
            np.log1p(goes["ydstogo"].to_numpy(dtype=float)),
            goes["yardline_100"].to_numpy(dtype=float) / 100.0,
        ]
    )
    X_go = np.column_stack([X_go_base, (implied_pos_pts - 22.5) / 5.0])
    y_go = goes["first_down"].to_numpy(dtype=float)

    def fit_go(X_mat: np.ndarray, y_vec: np.ndarray) -> np.ndarray:
        def go_obj(b: np.ndarray) -> tuple[float, np.ndarray]:
            eta = X_mat @ b
            nll = float(np.mean(np.logaddexp(0.0, eta) - y_vec * eta)) + 5e-4 * float(np.sum(b[1:] ** 2))
            p = expit(eta)
            g = (X_mat.T @ (p - y_vec)) / len(y_vec)
            g[1:] += 1e-3 * b[1:]
            return nll, g

        res = minimize(
            go_obj,
            np.zeros(X_mat.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 400},
        )
        if not res.success:
            raise RuntimeError(f"4th-down conversion optimization failed to converge: {res.message}")
        return np.asarray(res.x, dtype=float)

    go_tr = (goes["season"] <= train_cutoff_season).to_numpy()
    go_te = ~go_tr
    b_go_base_tr = fit_go(X_go_base[go_tr], y_go[go_tr])
    b_go_full_tr = fit_go(X_go[go_tr], y_go[go_tr])
    p_go_base_te = expit(X_go_base[go_te] @ b_go_base_tr)
    p_go_full_te = expit(X_go[go_te] @ b_go_full_tr)
    conv_val = {
        "test_plays": int(go_te.sum()),
        "brier_full": round(float(brier_score(y_go[go_te], p_go_full_te)), 5),
        "brier_dist_only": round(float(brier_score(y_go[go_te], p_go_base_te)), 5),
        "logloss_full": round(float(log_loss(y_go[go_te], p_go_full_te)), 5),
        "logloss_dist_only": round(float(log_loss(y_go[go_te], p_go_base_te)), 5),
    }

    conv_beta = fit_go(X_go, y_go)
    return conv_beta, conv_val


__all__ = [
    "TOUCHBACK_YARDLINE_100",
    "_build_punt_distributions",
    "_fit_conversion_submodel",
    "_fit_timeout_submodels",
    "_fit_wp_submodel",
]
