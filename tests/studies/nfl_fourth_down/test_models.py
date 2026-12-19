"""Offline statistical invariant tests for the end-to-end `fit_all_models` pipeline (zero skips)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from decision_lab.studies.nfl_fourth_down.ingest.datasets import load_wp_training_datasets
from decision_lab.studies.nfl_fourth_down.models.ewpa import evaluate_fourth_down_decision
from decision_lab.studies.nfl_fourth_down.models.pipeline import fit_all_models
from decision_lab.studies.nfl_fourth_down.models.types import (
    DecisionOptions,
    GameState,
    KickConditions,
)
from tests.studies.nfl_fourth_down.pbp_fixtures import (
    build_synthetic_fourth_downs,
    build_synthetic_kick_dataset,
    write_synthetic_pbp_parquets,
)


@pytest.fixture(scope="module")
def fitted_models(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Fit both Hierarchical Bayesian kicking and WP/Timeout models deterministically offline."""
    pbp_dir: Path = tmp_path_factory.mktemp("synthetic_pbp")
    rng = np.random.default_rng(2026)
    write_synthetic_pbp_parquets(pbp_dir, rng)

    kicks, fd_sel = build_synthetic_kick_dataset()
    fd_game = build_synthetic_fourth_downs(rng)
    fourth_downs = pd.concat([fd_game, fd_sel], ignore_index=True)
    wp_plays, close_finish_plays, late_q4_plays = load_wp_training_datasets(
        start_season=2023, end_season=2024, nflverse_dir=pbp_dir
    )
    return fit_all_models(kicks, fourth_downs, wp_plays, close_finish_plays, late_q4_plays)


def test_kick_distance_and_cold_monotonicity(fitted_models: dict[str, Any]) -> None:
    km = fitted_models["kick_model"]
    p_45 = km.predict_posterior(KickConditions(45, 0, 70, 0))["mean"]
    p_55 = km.predict_posterior(KickConditions(55, 0, 70, 0))["mean"]
    p_62 = km.predict_posterior(KickConditions(62, 0, 70, 0))["mean"]
    assert p_45 > p_55 > p_62

    p_dome_59 = km.predict_posterior(KickConditions(59, 0, 70, 0))["mean"]
    cold_59 = KickConditions(59, 1, 20, 14, wind_dir_deg=90, stadium_azimuth_deg=0)
    p_cold_59 = km.predict_posterior(cold_59)["mean"]
    assert p_dome_59 > p_cold_59

    eq = km.dome_equivalent_distance(cold_59)
    assert eq > 60.0


def test_timeout_cost_is_non_negative_and_raises_breakeven(fitted_models: dict[str, Any]) -> None:
    km = fitted_models["kick_model"]
    gm = fitted_models["game_models"]

    state = GameState(
        score_diff=10,
        game_seconds_remaining=1100,
        yardline_100=41,
        posteam_spread=-2.5,
        posteam_timeouts=3,
        defteam_timeouts=3,
        down=4,
        ydstogo=11,
    )
    cond = KickConditions(
        kick_distance=59,
        is_outdoor=1,
        temp_f=31,
        wind_mph=6,
        wind_dir_deg=225,
        stadium_azimuth_deg=0,
    )
    keep = evaluate_fourth_down_decision(km, gm, state, cond, DecisionOptions(burned_timeout_to_kick=False))
    burn = evaluate_fourth_down_decision(km, gm, state, cond, DecisionOptions(burned_timeout_to_kick=True))

    assert burn["ewpa"]["timeout_cost_wp_pct"] > 0.0
    assert burn["ewpa"]["breakeven_burn_to_pct"] > keep["ewpa"]["breakeven_keep_to_pct"]
    assert burn["ewpa"]["kick_vs_punt_pct"] < keep["ewpa"]["kick_vs_punt_pct"]


def test_walkforward_produces_calibrated_brier_and_logloss(fitted_models: dict[str, Any]) -> None:
    val = fitted_models["kick_model"].validation_metrics
    assert val["test_n"] > 0
    assert 0.05 < val["brier_full"] < 0.30
    assert 0.15 < val["logloss_full"] < 0.70
    assert val["brier_full"] <= val["brier_dist_only"] + 0.02


def test_fourth_down_conversion_and_wp_refinements(fitted_models: dict[str, Any]) -> None:
    gm = fitted_models["game_models"]

    p_short = gm.predict_fourth_down_conversion(ydstogo=1, yardline_100=40, posteam_spread=0.0, total_line=45.0)
    p_long = gm.predict_fourth_down_conversion(ydstogo=10, yardline_100=40, posteam_spread=0.0, total_line=45.0)
    assert p_short > p_long + 0.25

    cval = gm.conv_validation
    assert cval["test_plays"] > 0
    assert 0.05 < cval["brier_full"] < 0.35

    wval = gm.wp_validation
    assert wval["test_plays"] > 0
    assert 0.05 < wval["brier_model"] < 0.30
    assert 0.10 < wval["logloss_model"] < 0.65
