"""Structured value objects for NFL 4th-down kicking and win-probability inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class KickConditions:
    """Physical and seasonal conditions for a field goal attempt."""

    kick_distance: float
    is_outdoor: int
    temp_f: float
    wind_mph: float
    wind_dir_deg: float | None = None
    stadium_azimuth_deg: float = 0.0
    elevation_ft: float = 640.0
    dewpoint_f: float | None = None
    altimeter_inhg: float = 29.92
    has_precip: int = 0
    season: int = 2026


class KickPosteriorDict(TypedDict):
    """Typed posterior summary and draws dictionary returned by HierarchicalKickModel.predict_posterior."""

    mean: float
    median: float
    p05: float
    p95: float
    eta_mean: float
    eta_sd: float
    kicker_log_odds: float
    air_density_kg_m3: float
    crosswind_mph: float
    axial_wind_mph: float
    draws: NDArray[np.float64]


@dataclass(frozen=True)
class GameState:
    """Game clock, score, field position, market priors, and timeouts for WP evaluation."""

    score_diff: float
    game_seconds_remaining: float
    yardline_100: float
    posteam_spread: float
    posteam_timeouts: int
    defteam_timeouts: int
    down: int = 1
    ydstogo: int = 10
    total_line: float = 45.0
    half_seconds_remaining: float | None = None


@dataclass(frozen=True)
class DecisionOptions:
    """Optional kicker, timeout-burn, and distance override parameters for EWPA."""

    kicker_id: str | None = None
    burned_timeout_to_kick: bool = False
    kick_distance_override: float | None = None


@dataclass(frozen=True)
class WpFeatureArrays:
    """Vectorized play columns used to build the 13-feature WP design matrix."""

    score_diff: np.ndarray
    gsr: np.ndarray
    yardline_100: np.ndarray
    posteam_spread: np.ndarray
    posteam_timeouts: np.ndarray
    defteam_timeouts: np.ndarray
    down: np.ndarray
    ydstogo: np.ndarray
    total_line: np.ndarray | None = None
    half_seconds_remaining: np.ndarray | None = None


__all__ = [
    "DecisionOptions",
    "GameState",
    "KickConditions",
    "KickPosteriorDict",
    "WpFeatureArrays",
]
