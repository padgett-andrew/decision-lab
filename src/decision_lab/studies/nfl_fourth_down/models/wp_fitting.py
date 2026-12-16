"""Submodel fitting routines for Win Probability, Timeout Value, Punt, and 4th-Down models."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import brier_score_loss, log_loss

from decision_lab.studies.nfl_fourth_down.config import TRAIN_CUTOFF_SEASON
from decision_lab.studies.nfl_fourth_down.models.wp_features import build_wp_features_array


def _fit_wp_submodel(
    con: duckdb.DuckDBPyConnection,
    files_sql: str,
    train_cutoff_season: int = TRAIN_CUTOFF_SEASON,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit constrained outcome-based WP logistic model with walk-forward validation."""
    # Pull all regular-time plays with known final outcome (excluding ties for binary WP)
    plays = con.execute(
        f"""
        SELECT
            season,
            score_differential,
            game_seconds_remaining,
            half_seconds_remaining,
            yardline_100,
            CASE WHEN posteam = home_team THEN spread_line ELSE -spread_line END AS posteam_spread,
            COALESCE(total_line, 45.0) AS total_line,
            posteam_timeouts_remaining,
            defteam_timeouts_remaining,
            down,
            ydstogo,
            CASE
                WHEN posteam = home_team AND result > 0 THEN 1
                WHEN posteam = away_team AND result < 0 THEN 1
                ELSE 0
            END AS posteam_won,
            vegas_wp
        FROM read_parquet({files_sql}, union_by_name=true)
        WHERE down IN (1, 2, 3, 4)
          AND qtr IN (1, 2, 3, 4)
          AND result IS NOT NULL AND result != 0
          AND score_differential IS NOT NULL
          AND game_seconds_remaining IS NOT NULL
          AND half_seconds_remaining IS NOT NULL
          AND yardline_100 IS NOT NULL
          AND spread_line IS NOT NULL
          AND posteam_timeouts_remaining IS NOT NULL
          AND defteam_timeouts_remaining IS NOT NULL
          AND ydstogo IS NOT NULL
        """
    ).df()

    def make_X(df: pd.DataFrame) -> np.ndarray:
        return build_wp_features_array(
            df["score_differential"].to_numpy(dtype=float),
            df["game_seconds_remaining"].to_numpy(dtype=float),
            df["yardline_100"].to_numpy(dtype=float),
            df["posteam_spread"].to_numpy(dtype=float),
            df["posteam_timeouts_remaining"].to_numpy(dtype=float),
            df["defteam_timeouts_remaining"].to_numpy(dtype=float),
            df["down"].to_numpy(dtype=float),
            df["ydstogo"].to_numpy(dtype=float),
            df["total_line"].to_numpy(dtype=float),
            df["half_seconds_remaining"].to_numpy(dtype=float),
        )

    def fit_constrained_wp(X: np.ndarray, y: np.ndarray) -> np.ndarray:
        # Enforce physically consistent non-negative timeout equity
        bounds = [(None, None)] * X.shape[1]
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
            options={"ftol": 1e-12, "gtol": 1e-8},
        )
        return res.x

    # Walk-forward validation on 2024..2026
    tr = plays[plays["season"] <= train_cutoff_season]
    te = plays[plays["season"] > train_cutoff_season]
    X_tr, y_tr = make_X(tr), tr["posteam_won"].to_numpy(dtype=float)
    X_te, y_te = make_X(te), te["posteam_won"].to_numpy(dtype=float)

    beta_tr = fit_constrained_wp(X_tr, y_tr)
    p_te = expit(X_te @ beta_tr)
    te_vwp = te["vegas_wp"].to_numpy(dtype=float)
    valid_vwp = ~np.isnan(te_vwp)

    wp_val = {
        "test_plays": int(len(te)),
        "brier_model": round(float(brier_score_loss(y_te, p_te)), 5),
        "brier_nflverse_vegas_wp": round(
            float(brier_score_loss(y_te[valid_vwp], te_vwp[valid_vwp])), 5
        ),
        "logloss_model": round(float(log_loss(y_te, p_te)), 5),
        "logloss_nflverse_vegas_wp": round(
            float(log_loss(y_te[valid_vwp], np.clip(te_vwp[valid_vwp], 1e-6, 1 - 1e-6))), 5
        ),
    }

    # Full refit on 2016..2026
    X_all, y_all = make_X(plays), plays["posteam_won"].to_numpy(dtype=float)
    beta_full = fit_constrained_wp(X_all, y_all)
    return beta_full, wp_val


def _fit_timeout_submodels(
    con: duckdb.DuckDBPyConnection,
    files_sql: str,
) -> tuple[np.ndarray, float]:
    """Fit close-finish reachability logistic model and late-Q4 empirical timeout value."""
    # (a) Close-finish reachability: P(min |score_diff| in final 4 min <= 8)
    cf_df = con.execute(
        f"""
        WITH late_state AS (
            SELECT game_id, MIN(ABS(score_differential)) AS min_abs_diff_final_4m
            FROM read_parquet({files_sql}, union_by_name=true)
            WHERE qtr = 4 AND game_seconds_remaining BETWEEN 60 AND 240
              AND score_differential IS NOT NULL
            GROUP BY game_id
        )
        SELECT
            p.game_seconds_remaining AS gsr,
            p.score_differential AS sdiff,
            CASE WHEN p.posteam = p.home_team THEN p.spread_line ELSE -p.spread_line END AS sp,
            CASE WHEN l.min_abs_diff_final_4m <= 8 THEN 1.0 ELSE 0.0 END AS close_finish
        FROM read_parquet({files_sql}, union_by_name=true) p
        JOIN late_state l USING (game_id)
        WHERE p.qtr IN (3, 4)
          AND p.game_seconds_remaining BETWEEN 241 AND 1800
          AND p.down IN (1, 2, 3, 4)
          AND p.score_differential IS NOT NULL
          AND p.spread_line IS NOT NULL
        """
    ).df()
    sdiff_cf = cf_df["sdiff"].to_numpy(dtype=float)
    abs_cf = np.abs(sdiff_cf)
    gsr_cf = cf_df["gsr"].to_numpy(dtype=float)
    leader_sp = np.sign(sdiff_cf) * cf_df["sp"].to_numpy(dtype=float)
    X_cf = np.column_stack(
        [
            np.ones(len(cf_df)),
            abs_cf,
            gsr_cf / 1800.0,
            abs_cf / np.sqrt(np.maximum(60.0, gsr_cf - 200.0)),
            leader_sp / 10.0,
        ]
    )
    y_cf = cf_df["close_finish"].to_numpy(dtype=float)

    def cf_obj(b: np.ndarray) -> tuple[float, np.ndarray]:
        eta = X_cf @ b
        nll = float(np.mean(np.logaddexp(0.0, eta) - y_cf * eta)) + 1e-5 * float(np.sum(b[1:] ** 2))
        p = expit(eta)
        g = (X_cf.T @ (p - y_cf)) / len(y_cf)
        g[1:] += 2e-5 * b[1:]
        return nll, g

    close_finish_beta = minimize(cf_obj, np.zeros(5), jac=True, method="L-BFGS-B").x

    # (b) Empirical symmetric late-Q4 timeout value (final 4 minutes, <= 8 pts)
    late_df = con.execute(
        f"""
        SELECT
            score_differential AS sdiff,
            yardline_100 AS yl,
            game_seconds_remaining AS gsr,
            CASE WHEN posteam = home_team THEN spread_line ELSE -spread_line END AS sp,
            posteam_timeouts_remaining AS pto,
            defteam_timeouts_remaining AS dto,
            vegas_wp
        FROM read_parquet({files_sql}, union_by_name=true)
        WHERE qtr = 4 AND game_seconds_remaining BETWEEN 60 AND 240
          AND ABS(score_differential) <= 8
          AND down = 1 AND ydstogo = 10
          AND vegas_wp IS NOT NULL
          AND spread_line IS NOT NULL
        """
    ).df()
    X_late = np.column_stack(
        [
            np.ones(len(late_df)),
            late_df["sdiff"].to_numpy(dtype=float),
            late_df["yl"].to_numpy(dtype=float),
            late_df["gsr"].to_numpy(dtype=float),
            late_df["sp"].to_numpy(dtype=float),
            late_df["pto"].to_numpy(dtype=float),
            late_df["dto"].to_numpy(dtype=float),
        ]
    )
    y_late = late_df["vegas_wp"].to_numpy(dtype=float)
    late_ols, *_ = np.linalg.lstsq(X_late, y_late, rcond=None)
    # Average symmetric value of owning +1 TO across offensive & defensive late-game states
    late_to_value_wp = float(max(0.008, 0.5 * (late_ols[5] - late_ols[6])))
    return close_finish_beta, late_to_value_wp


def _build_punt_distributions(
    fourth_downs: pd.DataFrame,
) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    """Build empirical modern-era (2021+) net-punt landing distributions by yardline_100."""
    punts = fourth_downs[
        (fourth_downs["season"] >= 2021)
        & (fourth_downs["play_type"] == "punt")
        & (fourth_downs["kick_distance"].notna())
        & (fourth_downs["punt_blocked"].fillna(0) == 0)
        & (fourth_downs["yardline_100"].between(28, 82))
    ].copy()
    opp_yl = np.where(
        punts["touchback"].fillna(0) == 1,
        80.0,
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

    punt_dists: dict[int, np.ndarray] = {}
    punt_tb: dict[int, float] = {}
    for yl, grp in punts.groupby("yardline_100"):
        arr = grp["opp_yl100"].to_numpy(dtype=float)
        punt_dists[int(yl)] = arr
        punt_tb[int(yl)] = float(np.mean(arr == 80.0))
    return punt_dists, punt_tb


def _fit_conversion_submodel(
    fourth_downs: pd.DataFrame,
    train_cutoff_season: int = TRAIN_CUTOFF_SEASON,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit 4th-down conversion logistic model with Vegas-implied scoring & walk-forward check."""
    goes = fourth_downs[
        (fourth_downs["down"] == 4)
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
            nll = float(np.mean(np.logaddexp(0.0, eta) - y_vec * eta)) + 5e-4 * float(
                np.sum(b[1:] ** 2)
            )
            p = expit(eta)
            g = (X_mat.T @ (p - y_vec)) / len(y_vec)
            g[1:] += 1e-3 * b[1:]
            return nll, g

        return minimize(go_obj, np.zeros(X_mat.shape[1]), jac=True, method="L-BFGS-B").x

    # Walk-forward validation on 2024..2026 4th-down attempts
    go_tr = (goes["season"] <= train_cutoff_season).to_numpy()
    go_te = ~go_tr
    b_go_base_tr = fit_go(X_go_base[go_tr], y_go[go_tr])
    b_go_full_tr = fit_go(X_go[go_tr], y_go[go_tr])
    p_go_base_te = expit(X_go_base[go_te] @ b_go_base_tr)
    p_go_full_te = expit(X_go[go_te] @ b_go_full_tr)
    conv_val = {
        "test_plays": int(go_te.sum()),
        "brier_full": round(float(brier_score_loss(y_go[go_te], p_go_full_te)), 5),
        "brier_dist_only": round(float(brier_score_loss(y_go[go_te], p_go_base_te)), 5),
        "logloss_full": round(float(log_loss(y_go[go_te], p_go_full_te)), 5),
        "logloss_dist_only": round(float(log_loss(y_go[go_te], p_go_base_te)), 5),
    }

    conv_beta = fit_go(X_go, y_go)
    return conv_beta, conv_val


__all__ = [
    "_fit_wp_submodel",
    "_fit_timeout_submodels",
    "_build_punt_distributions",
    "_fit_conversion_submodel",
]
