"""Feature engineering for the calibrated Win Probability (WP) model."""

from __future__ import annotations

import numpy as np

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


def build_wp_features_array(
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
    """Build the 13-feature Win Probability design matrix for vectorized plays."""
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


def build_wp_features_single(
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
    """Build the 13-feature Win Probability vector for a single game state."""
    hsr = (
        float(half_seconds_remaining)
        if half_seconds_remaining is not None
        else (gsr - 1800.0 if gsr > 1800.0 else gsr)
    )
    return build_wp_features_array(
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


_build_wp_features_array = build_wp_features_array
_build_wp_features_single = build_wp_features_single

__all__ = [
    "WP_FEATURE_NAMES",
    "build_wp_features_array",
    "build_wp_features_single",
    "_build_wp_features_array",
    "_build_wp_features_single",
]
