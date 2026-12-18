"""Fixed-effects feature matrix construction for the hierarchical field-goal model."""

from __future__ import annotations

import numpy as np
import pandas as pd

from decision_lab.studies.nfl_fourth_down.models.physics import STANDARD_DOME_AIR_DENSITY

FEATURE_NAMES = [
    "intercept",
    "dist_c",
    "dist_long_hinge",
    "season_c",
    "is_outdoor",
    "air_density_delta",
    "cold_ball_stiffness",
    "crosswind_mph",
    "axial_wind_mph",
    "has_precip",
]


def build_kick_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Build fixed-effects design matrix for field goal make modeling."""
    dist = df["kick_distance"].to_numpy(dtype=float)
    season = df["season"].to_numpy(dtype=float)
    is_outdoor = df["is_outdoor"].to_numpy(dtype=float)
    air_density = df["air_density_kg_m3"].to_numpy(dtype=float)
    eff_temp = df["eff_temp_f"].to_numpy(dtype=float)
    crosswind = df["crosswind_mph"].to_numpy(dtype=float)
    axial_wind = df["axial_wind_mph"].to_numpy(dtype=float)
    has_precip = df["has_precip"].to_numpy(dtype=float)

    dist_c = dist - 50.0
    dist_long_hinge = np.maximum(0.0, dist - 52.0)
    season_c = season - 2021.0
    # Scaled in units of +0.1 kg/m^3 (~+8.3% air density)
    air_density_delta = (air_density - STANDARD_DOME_AIR_DENSITY) * 10.0
    # Additional cold football stiffness / footing penalty below 45°F outdoors
    cold_ball_stiffness = is_outdoor * np.maximum(0.0, 45.0 - eff_temp) / 10.0

    return np.column_stack(
        [
            np.ones(len(df), dtype=float),
            dist_c,
            dist_long_hinge,
            season_c,
            is_outdoor,
            air_density_delta,
            cold_ball_stiffness,
            crosswind,
            axial_wind,
            has_precip,
        ]
    )


__all__ = ["FEATURE_NAMES", "build_kick_feature_matrix"]
