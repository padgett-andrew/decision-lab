"""Calibrated Win Probability, Punt Net-Position, 4th-Down Conversion, and Explicit Timeout Value models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.special import expit

from decision_lab.studies.nfl_fourth_down.config import END_SEASON, NFLVERSE_DIR, START_SEASON
from decision_lab.studies.nfl_fourth_down.models.wp_features import (
    WP_FEATURE_NAMES,
    _build_wp_features_array,
    _build_wp_features_single,
)
from decision_lab.studies.nfl_fourth_down.models.wp_fitting import (
    _build_punt_distributions,
    _fit_conversion_submodel,
    _fit_timeout_submodels,
    _fit_wp_submodel,
)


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


def fit_game_decision_models(
    fourth_downs: pd.DataFrame,
    start_season: int = START_SEASON,
    end_season: int = END_SEASON,
    nflverse_dir: Path | None = None,
) -> GameDecisionModels:
    """Fit calibrated outcome-based Win Probability + Timeout Value + Punt + 4th-down models."""
    base_dir = NFLVERSE_DIR if nflverse_dir is None else nflverse_dir
    con = duckdb.connect()
    try:
        parquet_files = [
            str(base_dir / f"play_by_play_{s}.parquet")
            for s in range(start_season, end_season + 1)
        ]
        files_sql = "[" + ", ".join(f"'{p}'" for p in parquet_files) + "]"

        beta_full, wp_val = _fit_wp_submodel(con, files_sql)
        close_finish_beta, late_to_value_wp = _fit_timeout_submodels(con, files_sql)
    finally:
        con.close()

    punt_dists, punt_tb = _build_punt_distributions(fourth_downs)
    conv_beta, conv_val = _fit_conversion_submodel(fourth_downs)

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


__all__ = [
    "WP_FEATURE_NAMES",
    "_build_wp_features_array",
    "_build_wp_features_single",
    "GameDecisionModels",
    "fit_game_decision_models",
]
