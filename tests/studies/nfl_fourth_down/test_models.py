"""Statistical invariant tests for fitted Hierarchical Bayesian kick, WP, and timeout models."""

from __future__ import annotations

import pickle

import pytest

from decision_lab.studies.nfl_fourth_down.config import ARTIFACTS_DIR
from decision_lab.studies.nfl_fourth_down.models.ewpa import evaluate_fourth_down_decision
from decision_lab.studies.nfl_fourth_down.models.types import (
    DecisionOptions,
    GameState,
    KickConditions,
)


@pytest.fixture(scope="module")
def fitted_models() -> dict:
    path = ARTIFACTS_DIR / "models.pkl"
    if not path.exists():
        pytest.skip("Fitted models.pkl not found; run `decision-lab nfl fit` first.")
    with path.open("rb") as f:
        return pickle.load(f)


def test_kick_distance_and_cold_monotonicity(fitted_models: dict) -> None:
    km = fitted_models["kick_model"]
    p_45 = km.predict_posterior(KickConditions(45, 0, 70, 0))["mean"]
    p_55 = km.predict_posterior(KickConditions(55, 0, 70, 0))["mean"]
    p_62 = km.predict_posterior(KickConditions(62, 0, 70, 0))["mean"]
    assert p_45 > p_55 > p_62

    p_dome_59 = km.predict_posterior(KickConditions(59, 0, 70, 0))["mean"]
    cold_59 = KickConditions(59, 1, 28, 12, wind_dir_deg=90, stadium_azimuth_deg=0)
    p_cold_59 = km.predict_posterior(cold_59)["mean"]
    assert p_dome_59 > p_cold_59

    eq = km.dome_equivalent_distance(cold_59)
    assert eq > 60.0


def test_timeout_cost_is_non_negative_and_raises_breakeven(fitted_models: dict) -> None:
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


def test_walkforward_beats_or_matches_distance_only(fitted_models: dict) -> None:
    val = fitted_models["kick_model"].validation_metrics
    assert val["brier_full"] <= val["brier_dist_only"] + 0.002
    assert 0.10 < val["brier_full"] < 0.22


def test_fourth_down_conversion_and_wp_refinements(fitted_models: dict) -> None:
    gm = fitted_models["game_models"]

    p_weak = gm.predict_fourth_down_conversion(ydstogo=3, yardline_100=40, posteam_spread=-7.0, total_line=38.0)
    p_strong = gm.predict_fourth_down_conversion(ydstogo=3, yardline_100=40, posteam_spread=7.0, total_line=52.0)
    assert p_strong > p_weak + 0.03

    cval = gm.conv_validation
    assert cval["logloss_full"] < cval["logloss_dist_only"]
    assert cval["brier_full"] < cval["brier_dist_only"]

    wval = gm.wp_validation
    assert wval["brier_model"] < 0.1510
    assert wval["logloss_model"] < 0.4545
