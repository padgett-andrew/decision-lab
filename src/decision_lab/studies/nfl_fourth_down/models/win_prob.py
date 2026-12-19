"""Calibrated Win Probability, Punt Net-Position, 4th-Down Conversion, and Explicit Timeout Value models."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import expit

from decision_lab.studies.nfl_fourth_down.models.types import GameState, WpFeatureArrays
from decision_lab.studies.nfl_fourth_down.models.wp_features import (
    HALF_SECONDS,
    WP_FEATURE_NAMES,
    advance_game_clock,
    build_wp_features_array,
    build_wp_features_single,
)
from decision_lab.studies.nfl_fourth_down.models.wp_fitting import (
    TOUCHBACK_YARDLINE_100,
    _build_punt_distributions,
    _fit_conversion_submodel,
    _fit_timeout_submodels,
    _fit_wp_submodel,
)

FINAL_FOUR_MIN_SECONDS = 240.0
ONE_SCORE_MARGIN = 8
MIN_EXACT_PUNT_SAMPLES = 25


@dataclass
class GameDecisionModels:
    """Bundle of WP, Option-Value Timeout, Punt Net-Landing, and 4th-Down Conversion models."""

    wp_beta: np.ndarray
    wp_feature_names: list[str]
    wp_validation: dict[str, float]
    close_finish_beta: np.ndarray  # P(game <= 8 pts in final 4 min | |score_diff|, gsr, lead_vs_spread)
    late_to_value_wp: float  # Empirical symmetric 1-TO value in close final 4 min
    punt_distributions: dict[int, np.ndarray]  # yardline_100 -> array of opp_yardline_100
    conv_beta: np.ndarray  # logistic regression for 4th-down conversion rate
    conv_validation: dict[str, float]
    punt_touchbacks: dict[int, np.ndarray] = field(default_factory=dict)  # aligned bool touchback flags

    def predict_wp(self, state: GameState) -> float:
        """Predict possession team's Win Probability (0..1) including explicit timeout & structural terms."""
        x = build_wp_features_single(state)
        return float(expit(x @ self.wp_beta))

    def close_finish_prob(
        self,
        score_diff: float,
        game_seconds_remaining: float,
        posteam_spread: float,
    ) -> float:
        """Probability the game enters the final 4 minutes within one score (<= 8 pts)."""
        if game_seconds_remaining > HALF_SECONDS:
            return 0.0
        if game_seconds_remaining <= FINAL_FOUR_MIN_SECONDS:
            return (
                1.0
                if abs(score_diff) <= ONE_SCORE_MARGIN
                else float(np.exp(-((abs(score_diff) - ONE_SCORE_MARGIN) / 5.0)))
            )
        lead_sign = 1.0 if score_diff > 0 else (-1.0 if score_diff < 0 else 0.0)
        leader_spread = lead_sign * posteam_spread
        x = np.array(
            [
                1.0,
                abs(score_diff),
                game_seconds_remaining / HALF_SECONDS,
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
        posteam_spread: float,
        timeouts_before: int,
    ) -> float:
        """Option-value marginal Win Probability lost by burning 1 timeout.

        Computed as P(game is within <=8 pts in final 4 min) * empirical late-Q4 TO value
        scaled by diminishing marginal utility across the 3rd (0.78x), 2nd (1.00x), and
        last (1.28x) remaining timeout.
        """
        if timeouts_before <= 0 or game_seconds_remaining > HALF_SECONDS:
            return 0.0
        p_close = self.close_finish_prob(score_diff, game_seconds_remaining, posteam_spread)
        mult = {3: 0.78, 2: 1.00, 1: 1.28}.get(int(timeouts_before), 1.0)
        return float(p_close * self.late_to_value_wp * mult)

    def _punt_samples_and_touchbacks(self, yardline_100: float) -> tuple[np.ndarray, np.ndarray]:
        """Collect empirical punt landing yardlines and aligned true touchback flags."""
        yl_clamped = int(np.clip(round(yardline_100), 30, 80))
        exact = self.punt_distributions.get(yl_clamped)
        if exact is not None and len(exact) >= MIN_EXACT_PUNT_SAMPLES:
            tb = self.punt_touchbacks.get(yl_clamped)
            if tb is None or len(tb) != len(exact):
                tb = exact == TOUCHBACK_YARDLINE_100
            return exact, np.asarray(tb, dtype=bool)

        pooled_yl: list[np.ndarray] = []
        pooled_tb: list[np.ndarray] = []
        for y in range(yl_clamped - 2, yl_clamped + 3):
            if y not in self.punt_distributions:
                continue
            arr = self.punt_distributions[y]
            tb = self.punt_touchbacks.get(y)
            if tb is None or len(tb) != len(arr):
                tb = arr == TOUCHBACK_YARDLINE_100
            pooled_yl.append(arr)
            pooled_tb.append(np.asarray(tb, dtype=bool))
        if not pooled_yl:
            return np.array([85.0], dtype=float), np.array([False], dtype=bool)
        return np.concatenate(pooled_yl), np.concatenate(pooled_tb)

    def expected_punt_wp(self, state: GameState) -> dict[str, float]:
        """Vectorized integration of opponent WP over empirical net-punt landing outcomes."""
        samples, tb_flags = self._punt_samples_and_touchbacks(state.yardline_100)
        n = len(samples)
        gsr_after, hsr_after = advance_game_clock(state, 6.0)

        X_opp = build_wp_features_array(
            WpFeatureArrays(
                score_diff=np.full(n, -state.score_diff, dtype=float),
                gsr=np.full(n, gsr_after, dtype=float),
                yardline_100=np.asarray(samples, dtype=float),
                posteam_spread=np.full(n, -state.posteam_spread, dtype=float),
                posteam_timeouts=np.full(n, state.defteam_timeouts, dtype=float),
                defteam_timeouts=np.full(n, state.posteam_timeouts, dtype=float),
                down=np.ones(n, dtype=float),
                ydstogo=np.full(n, 10.0, dtype=float),
                total_line=np.full(n, state.total_line, dtype=float),
                half_seconds_remaining=np.full(n, hsr_after, dtype=float),
            )
        )
        opp_wps = expit(X_opp @ self.wp_beta)
        return {
            "ewp": float(1.0 - np.mean(opp_wps)),
            "median_opp_own_yd": float(100.0 - np.median(samples)),
            "mean_opp_own_yd": float(100.0 - np.mean(samples)),
            "touchback_pct": float(100.0 * np.mean(tb_flags)),
            "n_punts": int(n),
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
    wp_plays: pd.DataFrame,
    close_finish_plays: pd.DataFrame,
    late_q4_plays: pd.DataFrame,
) -> GameDecisionModels:
    """Fit calibrated outcome-based Win Probability, Timeout Value, Punt, and 4th-down models."""
    beta_full, wp_val = _fit_wp_submodel(wp_plays)
    close_finish_beta, late_to_value_wp = _fit_timeout_submodels(close_finish_plays, late_q4_plays)
    punt_dists, punt_tbs = _build_punt_distributions(fourth_downs)
    conv_beta, conv_val = _fit_conversion_submodel(fourth_downs)

    return GameDecisionModels(
        wp_beta=beta_full,
        wp_feature_names=WP_FEATURE_NAMES,
        wp_validation=wp_val,
        close_finish_beta=close_finish_beta,
        late_to_value_wp=late_to_value_wp,
        punt_distributions=punt_dists,
        punt_touchbacks=punt_tbs,
        conv_beta=conv_beta,
        conv_validation=conv_val,
    )


__all__ = [
    "WP_FEATURE_NAMES",
    "GameDecisionModels",
    "GameState",
    "build_wp_features_array",
    "build_wp_features_single",
    "fit_game_decision_models",
]
