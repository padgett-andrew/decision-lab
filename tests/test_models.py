"""Statistical invariant tests for fitted Hierarchical Bayesian kick, WP, and timeout models."""

import pickle

import pytest

from sports_decision_lab.config import ARTIFACTS_DIR
from sports_decision_lab.models.ewpa import evaluate_fourth_down_decision


@pytest.fixture(scope="module")
def fitted_models():
    path = ARTIFACTS_DIR / "models.pkl"
    if not path.exists():
        pytest.skip("Fitted models.pkl not found; run `sports-lab fit` first.")
    with path.open("rb") as f:
        return pickle.load(f)


def test_kick_distance_and_cold_monotonicity(fitted_models):
    km = fitted_models["kick_model"]
    p_45 = km.predict_posterior(45, 0, 70, 0)["mean"]
    p_55 = km.predict_posterior(55, 0, 70, 0)["mean"]
    p_62 = km.predict_posterior(62, 0, 70, 0)["mean"]
    assert p_45 > p_55 > p_62

    # Outdoor freezing + wind should be harder than 70F dome at 59 yds
    p_dome_59 = km.predict_posterior(59, 0, 70, 0)["mean"]
    p_cold_59 = km.predict_posterior(59, 1, 28, 12, wind_dir_deg=90, stadium_azimuth_deg=0)["mean"]
    assert p_dome_59 > p_cold_59

    # Dome-equivalent distance of a cold windy 59-yd kick must exceed 59 yards
    eq = km.dome_equivalent_distance(59, 1, 28, 12, wind_dir_deg=90, stadium_azimuth_deg=0)
    assert eq > 60.0


def test_timeout_cost_is_non_negative_and_raises_breakeven(fitted_models):
    km = fitted_models["kick_model"]
    gm = fitted_models["game_models"]

    keep = evaluate_fourth_down_decision(
        kick_model=km,
        game_models=gm,
        yardline_100=41,
        ydstogo=11,
        score_diff=10,
        game_seconds_remaining=1100,
        posteam_spread=-2.5,
        posteam_timeouts=3,
        defteam_timeouts=3,
        is_outdoor=1,
        temp_f=31,
        wind_mph=6,
        wind_dir_deg=225,
        stadium_azimuth_deg=0,
        burned_timeout_to_kick=False,
    )
    burn = evaluate_fourth_down_decision(
        kick_model=km,
        game_models=gm,
        yardline_100=41,
        ydstogo=11,
        score_diff=10,
        game_seconds_remaining=1100,
        posteam_spread=-2.5,
        posteam_timeouts=3,
        defteam_timeouts=3,
        is_outdoor=1,
        temp_f=31,
        wind_mph=6,
        wind_dir_deg=225,
        stadium_azimuth_deg=0,
        burned_timeout_to_kick=True,
    )

    assert burn["ewpa"]["timeout_cost_wp_pct"] > 0.0
    assert burn["ewpa"]["breakeven_burn_to_pct"] > keep["ewpa"]["breakeven_keep_to_pct"]
    assert burn["ewpa"]["kick_vs_punt_pct"] < keep["ewpa"]["kick_vs_punt_pct"]


def test_walkforward_beats_or_matches_distance_only(fitted_models):
    val = fitted_models["kick_model"].validation_metrics
    assert val["brier_full"] <= val["brier_dist_only"] + 0.002
    assert 0.10 < val["brier_full"] < 0.22
