"""Calibrated Win Probability, Punt Net-Position, 4th-Down Conversion, and Explicit Timeout Value models."""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import brier_score_loss, log_loss

from sports_decision_lab.config import END_SEASON, NFLVERSE_DIR, START_SEASON, TRAIN_CUTOFF_SEASON


@dataclass
class GameDecisionModels:
    """Bundle of WP, Option-Value Timeout, Punt Net-Landing, and 4th-Down Conversion models."""

    wp_beta: np.ndarray
    wp_feature_names: list[str]
    wp_validation: dict[str, float]
    close_finish_beta: np.ndarray  # P(game <= 8 pts in final 4 min | |score_diff|, gsr, lead_vs_spread)
    late_to_value_wp: float  # Empirical symmetric 1-TO value in close final 4 min
    punt_distributions: dict[int, np.ndarray]  # yardline_100 -> array of opp_yardline_100
    punt_touchback_rates: dict[int, float]
    conv_beta: np.ndarray  # logistic regression for 4th-down conversion rate
    conv_validation: dict[str, float]

    def predict_wp(
        self,
        score_diff: float,
        game_seconds_remaining: float,
        yardline_100: float,
        posteam_spread: float,
        posteam_timeouts: int,
        defteam_timeouts: int,
        down: int = 1,
        ydstogo: int = 10,
        total_line: float = 45.0,
        half_seconds_remaining: float | None = None,
    ) -> float:
        """Predict possession team's Win Probability (0..1) including explicit timeout & structural terms."""
        hsr = (
            float(half_seconds_remaining)
            if half_seconds_remaining is not None
            else (
                float(game_seconds_remaining - 1800.0)
                if game_seconds_remaining > 1800.0
                else float(game_seconds_remaining)
            )
        )
        x = _build_wp_features_single(
            score_diff=score_diff,
            gsr=game_seconds_remaining,
            yardline_100=yardline_100,
            posteam_spread=posteam_spread,
            posteam_timeouts=posteam_timeouts,
            defteam_timeouts=defteam_timeouts,
            down=down,
            ydstogo=ydstogo,
            total_line=total_line,
            half_seconds_remaining=hsr,
        )
        return float(expit(x @ self.wp_beta))

    def close_finish_prob(
        self,
        score_diff: float,
        game_seconds_remaining: float,
        posteam_spread: float,
    ) -> float:
        """Probability the game enters the final 4 minutes within one score (<= 8 pts)."""
        if game_seconds_remaining > 1800.0:
            # First-half timeouts do not carry into the 2nd half (separate 2-min drill value)
            return 0.0
        if game_seconds_remaining <= 240.0:
            return 1.0 if abs(score_diff) <= 8 else float(np.exp(-((abs(score_diff) - 8.0) / 5.0)))
        # Positive when the team currently leading is actually the underdog (more comeback risk)
        lead_sign = 1.0 if score_diff > 0 else (-1.0 if score_diff < 0 else 0.0)
        leader_spread = lead_sign * posteam_spread
        x = np.array(
            [
                1.0,
                abs(score_diff),
                game_seconds_remaining / 1800.0,
                abs(score_diff) / np.sqrt(max(60.0, game_seconds_remaining - 200.0)),
                leader_spread / 10.0,
            ],
            dtype=float,
        )
        return float(expit(x @ self.close_finish_beta))

    def timeout_value_wp(
        self,
        score_diff: float,
        game_seconds_remaining: float,
        yardline_100: float,
        posteam_spread: float,
        timeouts_before: int,
        defteam_timeouts: int,
    ) -> float:
        """Option-value marginal Win Probability lost by burning 1 timeout.

        Computed as P(game is within <=8 pts in final 4 min) * empirical late-Q4 TO value
        scaled by diminishing marginal utility across the 3rd (0.78x), 2nd (1.00x), and
        last (1.28x) remaining timeout.
        """
        if timeouts_before <= 0 or game_seconds_remaining > 1800.0:
            return 0.0
        p_close = self.close_finish_prob(score_diff, game_seconds_remaining, posteam_spread)
        # Diminishing marginal return: last TO is worth more than burning #1 of 3
        mult = {3: 0.78, 2: 1.00, 1: 1.28}.get(int(timeouts_before), 1.0)
        return float(p_close * self.late_to_value_wp * mult)

    def expected_punt_wp(
        self,
        score_diff: float,
        game_seconds_remaining: float,
        yardline_100: int,
        posteam_spread: float,
        posteam_timeouts: int,
        defteam_timeouts: int,
        total_line: float = 45.0,
    ) -> dict[str, float]:
        """Integrate opponent's WP over empirical net-punt landing outcomes from `yardline_100`."""
        yl_clamped = int(np.clip(round(yardline_100), 30, 80))
        # Gather empirical distribution within +-2 yards if exact yardline is sparse
        samples = self.punt_distributions.get(yl_clamped)
        if samples is None or len(samples) < 25:
            pooled = [
                self.punt_distributions[y]
                for y in range(yl_clamped - 2, yl_clamped + 3)
                if y in self.punt_distributions
            ]
            samples = np.concatenate(pooled) if pooled else np.array([85.0])

        opp_wps = np.array(
            [
                self.predict_wp(
                    score_diff=-score_diff,
                    game_seconds_remaining=max(5.0, game_seconds_remaining - 6.0),
                    yardline_100=float(opp_yl),
                    posteam_spread=-posteam_spread,
                    posteam_timeouts=defteam_timeouts,
                    defteam_timeouts=posteam_timeouts,
                    down=1,
                    ydstogo=10,
                    total_line=total_line,
                )
                for opp_yl in samples
            ]
        )
        return {
            "ewp": float(1.0 - np.mean(opp_wps)),
            "median_opp_own_yd": float(100.0 - np.median(samples)),
            "mean_opp_own_yd": float(100.0 - np.mean(samples)),
            "touchback_pct": float(100.0 * np.mean(samples == 80.0)),
            "n_punts": int(len(samples)),
        }

    def predict_fourth_down_conversion(
        self,
        ydstogo: float,
        yardline_100: float,
        posteam_spread: float = 0.0,
        total_line: float = 45.0,
    ) -> float:
        """Predict 4th-down conversion probability adjusted for Vegas-implied offensive scoring."""
        implied_pos_pts = 0.5 * (float(total_line) + float(posteam_spread))
        x = np.array(
            [
                1.0,
                float(ydstogo),
                np.log1p(float(ydstogo)),
                float(yardline_100) / 100.0,
                (implied_pos_pts - 22.5) / 5.0,
            ]
        )
        return float(expit(x @ self.conv_beta))


WP_FEATURE_NAMES = [
    "intercept",
    "score_diff_time_scaled",
    "score_diff_raw",
    "spread_time_scaled",
    "field_pos_adv",
    "down_penalty",
    "ydstogo_penalty",
    "timeout_diff_equity",
    "late_off_to_bonus",
    "scoring_zone_fp_sq",
    "field_pos_late_q4",
    "two_min_scoring_fp",
    "score_total_interaction",
]


def _build_wp_features_array(
    score_diff: np.ndarray,
    gsr: np.ndarray,
    yardline_100: np.ndarray,
    posteam_spread: np.ndarray,
    posteam_timeouts: np.ndarray,
    defteam_timeouts: np.ndarray,
    down: np.ndarray,
    ydstogo: np.ndarray,
    total_line: np.ndarray | None = None,
    half_seconds_remaining: np.ndarray | None = None,
) -> np.ndarray:
    t_frac = np.clip(gsr / 3600.0, 0.002, 1.0)
    tot = np.full_like(score_diff, 45.0, dtype=float) if total_line is None else total_line
    hsr = (
        np.where(gsr > 1800.0, gsr - 1800.0, gsr)
        if half_seconds_remaining is None
        else half_seconds_remaining
    )
    # Standard Brownian-bridge scaling: lead matters proportionally to score_diff / sqrt(time_remaining)
    score_time_scaled = score_diff / np.sqrt(gsr + 45.0)
    spread_time_scaled = posteam_spread * np.sqrt(t_frac)
    # Field position value (normalized around midfield=0, positive near opponent goal line)
    field_pos_adv = (50.0 - yardline_100) / 50.0
    # Down & distance cost
    down_penalty = (down - 1.0) * (1.0 - 0.3 * (yardline_100 / 100.0))
    ydstogo_penalty = np.log1p(np.clip(ydstogo, 1.0, 30.0)) * (down >= 2).astype(float)

    # Explicit 2nd-half timeout equity:
    # With multiple possessions left in Q3/Q4, timeout value is primarily symmetric
    # rest-of-game clock-control equity (sqrt(off_to) - sqrt(def_to)) weighted by
    # probability the game is close late, plus a late-Q4 possession-specific bonus.
    second_half = (gsr <= 1800.0).astype(float)
    closeness = np.exp(-((np.abs(score_diff) / 11.5) ** 1.5))
    half_weight = second_half * (0.45 + 0.55 * np.exp(-gsr / 600.0))
    timeout_diff_equity = (
        (np.sqrt(np.clip(posteam_timeouts, 0, 3)) - np.sqrt(np.clip(defteam_timeouts, 0, 3)))
        * closeness
        * half_weight
    )
    late_q4 = (gsr <= 300.0).astype(float)
    late_off_to_bonus = (
        np.sqrt(np.clip(posteam_timeouts, 0, 3))
        * np.exp(-((np.abs(score_diff) / 7.5) ** 1.5))
        * late_q4
    )

    # Walk-forward validated structural & scoring-environment terms:
    # - Red-zone / opponent-territory non-linearity (positive half only)
    # - Exponential late-Q4 field-position urgency (avoids smearing into Q3)
    # - 2-minute half-end boost in opponent scoring territory only
    # - Scoring-environment (Vegas O/U) lead-safety scaling
    scoring_zone_fp = np.maximum(0.0, field_pos_adv)
    scoring_zone_fp_sq = scoring_zone_fp**2
    field_pos_late_q4 = field_pos_adv * np.exp(-gsr / 450.0)
    two_min_scoring_fp = (hsr <= 120.0).astype(float) * scoring_zone_fp
    score_total_interaction = score_time_scaled * ((tot - 45.0) / 10.0)

    return np.column_stack(
        [
            np.ones_like(score_diff, dtype=float),
            score_time_scaled,
            score_diff / 10.0,
            spread_time_scaled,
            field_pos_adv,
            down_penalty,
            ydstogo_penalty,
            timeout_diff_equity,
            late_off_to_bonus,
            scoring_zone_fp_sq,
            field_pos_late_q4,
            two_min_scoring_fp,
            score_total_interaction,
        ]
    )


def _build_wp_features_single(
    score_diff: float,
    gsr: float,
    yardline_100: float,
    posteam_spread: float,
    posteam_timeouts: int,
    defteam_timeouts: int,
    down: int,
    ydstogo: int,
    total_line: float = 45.0,
    half_seconds_remaining: float | None = None,
) -> np.ndarray:
    hsr = (
        float(half_seconds_remaining)
        if half_seconds_remaining is not None
        else (gsr - 1800.0 if gsr > 1800.0 else gsr)
    )
    return _build_wp_features_array(
        np.array([score_diff], dtype=float),
        np.array([gsr], dtype=float),
        np.array([yardline_100], dtype=float),
        np.array([posteam_spread], dtype=float),
        np.array([posteam_timeouts], dtype=float),
        np.array([defteam_timeouts], dtype=float),
        np.array([down], dtype=float),
        np.array([ydstogo], dtype=float),
        np.array([total_line], dtype=float),
        np.array([hsr], dtype=float),
    )[0]


def fit_game_decision_models(
    fourth_downs: pd.DataFrame,
    start_season: int = START_SEASON,
    end_season: int = END_SEASON,
) -> GameDecisionModels:
    """Fit calibrated outcome-based Win Probability + Timeout Value + Punt + 4th-down models."""
    con = duckdb.connect()
    parquet_files = [
        str(NFLVERSE_DIR / f"play_by_play_{s}.parquet")
        for s in range(start_season, end_season + 1)
    ]
    files_sql = "[" + ", ".join(f"'{p}'" for p in parquet_files) + "]"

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
        return _build_wp_features_array(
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
    tr = plays[plays["season"] <= TRAIN_CUTOFF_SEASON]
    te = plays[plays["season"] > TRAIN_CUTOFF_SEASON]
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

    # Option-Value Timeout Sub-Models:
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

    # Empirical punt landing distributions (2021..2026 modern era)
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

    # 4th-down conversion logistic model (2016..2026) with Vegas-implied team scoring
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
    go_tr = (goes["season"] <= TRAIN_CUTOFF_SEASON).to_numpy()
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

    return GameDecisionModels(
        wp_beta=beta_full,
        wp_feature_names=WP_FEATURE_NAMES,
        wp_validation=wp_val,
        close_finish_beta=close_finish_beta,
        late_to_value_wp=late_to_value_wp,
        punt_distributions=punt_dists,
        punt_touchback_rates=punt_tb,
        conv_beta=conv_beta,
        conv_validation=conv_val,
    )
