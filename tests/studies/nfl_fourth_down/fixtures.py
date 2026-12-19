"""Shared deterministic synthetic model fixtures for NFL 4th-down offline tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from decision_lab.studies.nfl_fourth_down.models.kicking import FEATURE_NAMES, HierarchicalKickModel
from decision_lab.studies.nfl_fourth_down.models.win_prob import WP_FEATURE_NAMES, GameDecisionModels
from tests.studies.nfl_fourth_down.explorer_fixtures import (
    KickRowSpec,
    make_kick_row,
    make_synthetic_kicks_and_fourth_downs,
)

REALISTIC_WP_BETA = np.array(
    [
        0.339423,
        4.495394,
        0.423186,
        0.162953,
        0.331217,
        -0.111417,
        -0.006322,
        0.02,
        0.355322,
        0.05794,
        1.113925,
        0.324512,
        -0.584812,
    ],
    dtype=float,
)
REALISTIC_CLOSE_FINISH_BETA = np.array([3.5919, -0.145149, -1.790733, -1.630255, -0.615252], dtype=float)
REALISTIC_CONV_BETA = np.array([0.911914, -0.081469, -0.50003, 0.596434, 0.142457], dtype=float)


def make_synthetic_models() -> tuple[HierarchicalKickModel, GameDecisionModels]:
    """Build deterministic realistic synthetic kick and game decision models."""
    kick_beta = np.array(
        [1.04491, -0.101897, 0.002885, 0.039773, -0.066869, -0.026168, -0.076547, -0.015488, -0.011652, -0.07766],
        dtype=float,
    )
    kickers_data = [
        ("00-0039901", "T.Smack", 24, 19, 6, 4, 2026, "GB", -0.05, 0.16, -0.85),
        ("00-0039902", "A.Borregales", 28, 25, 8, 6, 2026, "NE", 0.22, 0.14, 3.60),
        ("00-0030001", "B.Aubrey", 95, 86, 30, 26, 2026, "DAL", 0.45, 0.11, 6.80),
        ("00-0030002", "C.Boswell", 140, 125, 35, 29, 2026, "PIT", 0.35, 0.10, 5.40),
        ("00-0030003", "H.Butker", 150, 134, 32, 24, 2026, "KC", 0.30, 0.10, 4.70),
        ("00-0030004", "J.Elliott", 130, 110, 28, 20, 2026, "PHI", 0.15, 0.11, 2.40),
        ("00-0030005", "T.Bass", 115, 96, 25, 17, 2026, "BUF", 0.08, 0.11, 1.30),
        ("00-0030006", "J.Bates", 55, 48, 16, 12, 2026, "DET", 0.18, 0.13, 2.95),
        ("00-0030007", "C.Dicker", 90, 82, 20, 16, 2026, "LAC", 0.38, 0.11, 5.90),
        ("00-0030008", "W.Lutz", 120, 102, 24, 17, 2026, "DEN", 0.02, 0.11, 0.35),
        ("00-0030009", "R.Retired", 80, 65, 12, 8, 2022, "CHI", -0.10, 0.12, -1.70),
    ]
    cols = [
        "kicker_key",
        "kicker_name",
        "attempts",
        "made",
        "attempts_50plus",
        "made_50plus",
        "last_season",
        "last_team",
        "theta_mean",
        "theta_sd",
        "fg_over_expected_50yd_pct",
    ]
    kicker_meta = pd.DataFrame(kickers_data, columns=cols)
    kicker_to_idx = {k: i for i, k in enumerate(kicker_meta["kicker_key"])}
    theta = kicker_meta["theta_mean"].to_numpy(dtype=float)
    p_fixed = len(kick_beta)
    diag_vars = np.concatenate([np.full(p_fixed, 0.004), kicker_meta["theta_sd"].to_numpy() ** 2])
    cov_full = np.diag(diag_vars)
    for k_idx in range(len(theta)):
        cross = np.linspace(-0.00045, 0.00035, p_fixed) * (1.0 - 0.05 * (k_idx % 5))
        cov_full[:p_fixed, p_fixed + k_idx] = cross
        cov_full[p_fixed + k_idx, :p_fixed] = cross

    kick_model = HierarchicalKickModel(
        beta=kick_beta,
        theta=theta,
        tau=0.20533,
        cov_full=cov_full,
        kicker_to_idx=kicker_to_idx,
        kicker_meta=kicker_meta,
        feature_names=list(FEATURE_NAMES),
        train_metrics={
            "n_kicks": 500,
            "n_kickers": len(kicker_meta),
            "tau_kicker_sd": 0.2053,
            "log_marginal_likelihood": -210.5,
            "in_sample_brier": 0.145,
            "in_sample_logloss": 0.44,
        },
        validation_metrics={
            "train_seasons": "2016–2023",
            "test_seasons": "2024–2026",
            "test_n": 120,
            "brier_full": 0.151,
            "brier_dist_only": 0.155,
            "logloss_full": 0.452,
            "logloss_dist_only": 0.461,
            "brier_50plus_full": 0.21,
            "brier_50plus_dist_only": 0.22,
            "mean_pred_test": 0.78,
            "obs_rate_test": 0.77,
        },
        calibration_bins=[
            {"pred_mean": 0.55, "obs_rate": 0.54, "n": 40},
            {"pred_mean": 0.75, "obs_rate": 0.76, "n": 40},
            {"pred_mean": 0.90, "obs_rate": 0.91, "n": 40},
        ],
        selection_diagnostics={
            "range_label": "4th downs from opp 40–44 (57–61 yd FG range), non-end-of-half, 2016–2026",
            "attempt_rate_by_env": [
                {
                    "bucket": "Dome / Closed Roof",
                    "fourth_downs": 10,
                    "fg_attempts": 7,
                    "attempt_rate_pct": 70.0,
                    "fg_make_rate_pct": 71.4,
                }
            ],
            "cold_58plus_end_of_half_share_pct": 50.0,
        },
    )

    rng = np.random.default_rng(42)
    punt_dists: dict[int, np.ndarray] = {}
    punt_tbs: dict[int, np.ndarray] = {}
    for yl in range(30, 81):
        arr = np.clip(rng.normal(loc=min(92.0, 100.0 - yl + 40.0), scale=5.0, size=35), 50.0, 97.0)
        tb = np.zeros(35, dtype=bool)
        arr[:3] = 80.0
        tb[:3] = True
        punt_dists[yl] = arr
        punt_tbs[yl] = tb

    game_models = GameDecisionModels(
        wp_beta=REALISTIC_WP_BETA.copy(),
        wp_feature_names=list(WP_FEATURE_NAMES),
        wp_validation={
            "test_plays": 400,
            "brier_model": 0.148,
            "brier_nflverse_vegas_wp": 0.147,
            "logloss_model": 0.449,
            "logloss_nflverse_vegas_wp": 0.447,
        },
        close_finish_beta=REALISTIC_CLOSE_FINISH_BETA.copy(),
        late_to_value_wp=0.01404,
        punt_distributions=punt_dists,
        punt_touchbacks=punt_tbs,
        conv_beta=REALISTIC_CONV_BETA.copy(),
        conv_validation={
            "test_plays": 120,
            "brier_full": 0.215,
            "brier_dist_only": 0.220,
            "logloss_full": 0.618,
            "logloss_dist_only": 0.625,
        },
    )
    return kick_model, game_models


__all__ = [
    "REALISTIC_CLOSE_FINISH_BETA",
    "REALISTIC_CONV_BETA",
    "REALISTIC_WP_BETA",
    "KickRowSpec",
    "make_kick_row",
    "make_synthetic_kicks_and_fourth_downs",
    "make_synthetic_models",
]
