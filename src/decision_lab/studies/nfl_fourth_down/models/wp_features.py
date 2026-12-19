"""Feature engineering and half-aware clock transitions for the calibrated Win Probability (WP) model."""

from __future__ import annotations

import numpy as np

from decision_lab.studies.nfl_fourth_down.models.types import GameState, WpFeatureArrays

HALF_SECONDS = 1800.0
SECOND_DOWN = 2
LATE_Q4_SECONDS = 300.0
TWO_MIN_WARNING_SECONDS = 120.0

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


def resolve_half_seconds(state: GameState) -> float:
    """Resolve half_seconds_remaining cleanly from explicit override or game_seconds_remaining."""
    gsr = max(0.0, float(state.game_seconds_remaining))
    if state.half_seconds_remaining is not None:
        return max(0.0, float(state.half_seconds_remaining))
    return gsr - HALF_SECONDS if gsr > HALF_SECONDS else gsr


def is_first_half_state(state: GameState) -> bool:
    """Return True when `state` is in the 1st half (including expired end-of-Q2 halftime)."""
    gsr = max(0.0, float(state.game_seconds_remaining))
    hsr = resolve_half_seconds(state)
    return gsr > HALF_SECONDS or (gsr == HALF_SECONDS and hsr == 0.0)


def advance_game_clock(state: GameState, elapsed_seconds: float) -> tuple[float, float]:
    """Advance (gsr, hsr) by `elapsed_seconds` without wrapping across halftime or increasing clock.

    - In the 1st half (`gsr > 1800`), the clock clamps at halftime `(1800.0, 0.0)` instead of
      bleeding into Q3 (`< 1800`).
    - In the 2nd half (`gsr <= 1800`), the clock clamps at `(0.0, 0.0)` and never increases when
      `gsr < elapsed_seconds`.
    """
    elapsed = max(0.0, float(elapsed_seconds))
    gsr = max(0.0, float(state.game_seconds_remaining))
    hsr = resolve_half_seconds(state)

    if is_first_half_state(state):
        gsr_after = max(HALF_SECONDS, gsr - elapsed)
        hsr_after = max(0.0, hsr - elapsed)
        return gsr_after, hsr_after

    gsr_after = max(0.0, gsr - elapsed)
    hsr_after = max(0.0, hsr - elapsed)
    return gsr_after, hsr_after


def build_wp_features_array(inputs: WpFeatureArrays) -> np.ndarray:
    """Build the 13-feature Win Probability design matrix for vectorized plays."""
    score_diff = inputs.score_diff
    gsr = np.maximum(0.0, inputs.gsr)
    yardline_100 = inputs.yardline_100
    t_frac = np.clip(gsr / 3600.0, 0.002, 1.0)
    tot = np.full_like(score_diff, 45.0, dtype=float) if inputs.total_line is None else inputs.total_line
    hsr = (
        np.where(gsr > HALF_SECONDS, gsr - HALF_SECONDS, gsr)
        if inputs.half_seconds_remaining is None
        else np.maximum(0.0, inputs.half_seconds_remaining)
    )
    # Standard Brownian-bridge scaling: lead matters proportionally to score_diff / sqrt(time_remaining)
    score_time_scaled = score_diff / np.sqrt(gsr + 45.0)
    spread_time_scaled = inputs.posteam_spread * np.sqrt(t_frac)
    # Field position value (normalized around midfield=0, positive near opponent goal line)
    field_pos_adv = (50.0 - yardline_100) / 50.0
    # Down & distance cost
    down_penalty = (inputs.down - 1.0) * (1.0 - 0.3 * (yardline_100 / 100.0))
    ydstogo_penalty = np.log1p(np.clip(inputs.ydstogo, 1.0, 30.0)) * (inputs.down >= SECOND_DOWN).astype(float)

    # Explicit 2nd-half timeout equity:
    # End-of-Q2 halftime has gsr == 1800 and hsr == 0 -> still 1st half (second_half = 0).
    # Start of Q3 has gsr == 1800 and hsr > 0 -> 2nd half (second_half = 1).
    second_half = ((gsr < HALF_SECONDS) | ((gsr == HALF_SECONDS) & (hsr > 0.0))).astype(float)
    closeness = np.exp(-((np.abs(score_diff) / 11.5) ** 1.5))
    half_weight = second_half * (0.45 + 0.55 * np.exp(-gsr / 600.0))
    timeout_diff_equity = (
        (np.sqrt(np.clip(inputs.posteam_timeouts, 0, 3)) - np.sqrt(np.clip(inputs.defteam_timeouts, 0, 3)))
        * closeness
        * half_weight
    )
    late_q4 = (gsr <= LATE_Q4_SECONDS).astype(float)
    late_off_to_bonus = (
        np.sqrt(np.clip(inputs.posteam_timeouts, 0, 3)) * np.exp(-((np.abs(score_diff) / 7.5) ** 1.5)) * late_q4
    )

    # Walk-forward validated structural & scoring-environment terms
    scoring_zone_fp = np.maximum(0.0, field_pos_adv)
    scoring_zone_fp_sq = scoring_zone_fp**2
    field_pos_late_q4 = field_pos_adv * np.exp(-gsr / 450.0)
    two_min_scoring_fp = ((hsr > 0.0) & (hsr <= TWO_MIN_WARNING_SECONDS)).astype(float) * scoring_zone_fp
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


def build_wp_features_single(state: GameState) -> np.ndarray:
    """Build the 13-feature Win Probability vector for a single game state."""
    gsr = max(0.0, float(state.game_seconds_remaining))
    hsr = resolve_half_seconds(state)
    matrix = build_wp_features_array(
        WpFeatureArrays(
            score_diff=np.array([state.score_diff], dtype=float),
            gsr=np.array([gsr], dtype=float),
            yardline_100=np.array([state.yardline_100], dtype=float),
            posteam_spread=np.array([state.posteam_spread], dtype=float),
            posteam_timeouts=np.array([state.posteam_timeouts], dtype=float),
            defteam_timeouts=np.array([state.defteam_timeouts], dtype=float),
            down=np.array([state.down], dtype=float),
            ydstogo=np.array([state.ydstogo], dtype=float),
            total_line=np.array([state.total_line], dtype=float),
            half_seconds_remaining=np.array([hsr], dtype=float),
        )
    )
    return np.asarray(matrix[0], dtype=float)


__all__ = [
    "HALF_SECONDS",
    "WP_FEATURE_NAMES",
    "advance_game_clock",
    "build_wp_features_array",
    "build_wp_features_single",
    "is_first_half_state",
    "resolve_half_seconds",
]
