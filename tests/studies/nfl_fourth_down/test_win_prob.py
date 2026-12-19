"""Standalone CI-runnable unit tests for Win Probability, Timeout Value, Punt, and 4th-Down models."""

from __future__ import annotations

import math
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from decision_lab.studies.nfl_fourth_down.ingest.datasets import load_wp_training_datasets
from decision_lab.studies.nfl_fourth_down.models.types import GameState, WpFeatureArrays
from decision_lab.studies.nfl_fourth_down.models.win_prob import (
    WP_FEATURE_NAMES,
    GameDecisionModels,
    build_wp_features_array,
    build_wp_features_single,
    fit_game_decision_models,
)
from decision_lab.studies.nfl_fourth_down.models.wp_features import advance_game_clock
from tests.studies.nfl_fourth_down.fixtures import (
    REALISTIC_CLOSE_FINISH_BETA,
    REALISTIC_CONV_BETA,
    REALISTIC_WP_BETA,
)
from tests.studies.nfl_fourth_down.pbp_fixtures import (
    build_synthetic_fourth_downs,
    write_synthetic_pbp_parquets,
)


def _make_punt_distributions() -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    rng = np.random.default_rng(123)
    dists: dict[int, np.ndarray] = {}
    tbs: dict[int, np.ndarray] = {}
    for yl in range(30, 81):
        net_punt = rng.normal(loc=41.0, scale=6.0, size=40)
        raw_opp_yl = 100.0 - (yl - net_punt)
        is_tb = raw_opp_yl >= 100.0
        opp_yl = np.where(is_tb, 80.0, np.clip(raw_opp_yl, 5.0, 98.0))
        dists[yl] = opp_yl
        tbs[yl] = is_tb
    return dists, tbs


@pytest.fixture(scope="module")
def game_models() -> GameDecisionModels:
    punt_dists, punt_tbs = _make_punt_distributions()
    return GameDecisionModels(
        wp_beta=REALISTIC_WP_BETA.copy(),
        wp_feature_names=list(WP_FEATURE_NAMES),
        wp_validation={
            "test_plays": 1000,
            "brier_model": 0.148,
            "brier_nflverse_vegas_wp": 0.147,
            "logloss_model": 0.449,
            "logloss_nflverse_vegas_wp": 0.447,
        },
        close_finish_beta=REALISTIC_CLOSE_FINISH_BETA.copy(),
        late_to_value_wp=0.014,
        punt_distributions=punt_dists,
        punt_touchbacks=punt_tbs,
        conv_beta=REALISTIC_CONV_BETA.copy(),
        conv_validation={
            "test_plays": 250,
            "brier_full": 0.215,
            "brier_dist_only": 0.219,
            "logloss_full": 0.618,
            "logloss_dist_only": 0.625,
        },
    )


def test_wp_feature_exports_and_single_array_parity() -> None:
    assert len(WP_FEATURE_NAMES) == 13
    single = build_wp_features_single(
        GameState(
            score_diff=7.0,
            game_seconds_remaining=900.0,
            yardline_100=35.0,
            posteam_spread=-2.5,
            posteam_timeouts=3,
            defteam_timeouts=2,
            down=2,
            ydstogo=8,
            total_line=48.5,
            half_seconds_remaining=900.0,
        )
    )
    arr = build_wp_features_array(
        WpFeatureArrays(
            score_diff=np.array([7.0]),
            gsr=np.array([900.0]),
            yardline_100=np.array([35.0]),
            posteam_spread=np.array([-2.5]),
            posteam_timeouts=np.array([3.0]),
            defteam_timeouts=np.array([2.0]),
            down=np.array([2.0]),
            ydstogo=np.array([8.0]),
            total_line=np.array([48.5]),
            half_seconds_remaining=np.array([900.0]),
        )
    )
    assert single.shape == (13,)
    assert arr.shape == (1, 13)
    np.testing.assert_allclose(single, arr[0], rtol=0, atol=1e-12)


def test_predict_wp_strict_bounds_across_extreme_states(game_models: GameDecisionModels) -> None:
    for score_diff in (-40.0, -14.0, 0.0, 14.0, 40.0):
        for gsr in (0.0, 1.0, 60.0, 900.0, 1800.0, 3600.0):
            for yl in (1.0, 25.0, 50.0, 75.0, 99.0):
                for down in (1, 2, 3, 4):
                    for ydstogo in (1, 10, 30):
                        wp = game_models.predict_wp(
                            GameState(
                                score_diff=score_diff,
                                game_seconds_remaining=gsr,
                                yardline_100=yl,
                                posteam_spread=0.0,
                                posteam_timeouts=2,
                                defteam_timeouts=2,
                                down=down,
                                ydstogo=ydstogo,
                            )
                        )
                        assert math.isfinite(wp)
                        assert 0.0 < wp < 1.0


def test_predict_wp_monotonicity_and_late_clock_amplification(game_models: GameDecisionModels) -> None:
    wps_score = [game_models.predict_wp(GameState(sd, 1200.0, 50.0, 0.0, 3, 3)) for sd in (-21, -7, 0, 7, 21)]
    assert all(a < b for a, b in pairwise(wps_score))

    wps_field = [
        game_models.predict_wp(GameState(0.0, 1200.0, yl, 0.0, 3, 3)) for yl in (90.0, 70.0, 50.0, 30.0, 10.0)
    ]
    assert all(a < b for a, b in pairwise(wps_field))

    wps_spread = [
        game_models.predict_wp(GameState(0.0, 2400.0, 50.0, sp, 3, 3)) for sp in (-10.0, -3.5, 0.0, 3.5, 10.0)
    ]
    assert all(a < b for a, b in pairwise(wps_spread))

    for gsr in (600.0, 150.0):
        wps_to = [game_models.predict_wp(GameState(0.0, gsr, 50.0, 0.0, pto, 2)) for pto in (0, 1, 2, 3)]
        assert all(a < b for a, b in pairwise(wps_to))

    wp_lead_late = game_models.predict_wp(GameState(7.0, 120.0, 50.0, 0.0, 2, 2))
    wp_lead_mid = game_models.predict_wp(GameState(7.0, 900.0, 50.0, 0.0, 2, 2))
    wp_lead_early = game_models.predict_wp(GameState(7.0, 2400.0, 50.0, 0.0, 2, 2))
    assert wp_lead_late > wp_lead_mid > wp_lead_early

    wp_trail_late = game_models.predict_wp(GameState(-7.0, 120.0, 50.0, 0.0, 2, 2))
    wp_trail_early = game_models.predict_wp(GameState(-7.0, 2400.0, 50.0, 0.0, 2, 2))
    assert wp_trail_late < wp_trail_early


def test_half_seconds_remaining_derivation_override_and_clock_advance(game_models: GameDecisionModels) -> None:
    s_1801 = GameState(0.0, 1801.0, 25.0, 0.0, 3, 3, 1, 10)
    s_1800 = GameState(0.0, 1800.0, 25.0, 0.0, 3, 3, 1, 10)
    two_min_idx = WP_FEATURE_NAMES.index("two_min_scoring_fp")
    assert build_wp_features_single(s_1801)[two_min_idx] == pytest.approx(0.5)
    assert build_wp_features_single(s_1800)[two_min_idx] == 0.0

    s_1801_ovr = GameState(0.0, 1801.0, 25.0, 0.0, 3, 3, 1, 10, half_seconds_remaining=1800.0)
    s_1800_ovr = GameState(0.0, 1800.0, 25.0, 0.0, 3, 3, 1, 10, half_seconds_remaining=60.0)
    assert build_wp_features_single(s_1801_ovr)[two_min_idx] == 0.0
    assert build_wp_features_single(s_1800_ovr)[two_min_idx] == pytest.approx(0.5)

    assert game_models.predict_wp(s_1801) > game_models.predict_wp(s_1801_ovr)
    assert game_models.predict_wp(s_1800_ovr) > game_models.predict_wp(s_1800)

    assert advance_game_clock(GameState(0.0, 2400.0, 50.0, 0.0, 3, 3), 5.0) == (2395.0, 595.0)
    assert advance_game_clock(GameState(0.0, 1803.0, 50.0, 0.0, 3, 3), 5.0) == (1800.0, 0.0)
    assert advance_game_clock(GameState(0.0, 1800.0, 50.0, 0.0, 3, 3), 5.0) == (1795.0, 1795.0)
    assert advance_game_clock(GameState(0.0, 3.0, 50.0, 0.0, 3, 3), 5.0) == (0.0, 0.0)


def test_close_finish_prob_and_timeout_value_invariants(game_models: GameDecisionModels) -> None:
    for gsr in (1801.0, 2400.0, 3600.0):
        assert game_models.close_finish_prob(10.0, gsr, -3.5) == 0.0
        assert game_models.timeout_value_wp(3.0, gsr, 0.0, 3) == 0.0

    for gsr in (240.0, 120.0, 15.0):
        for sd in (-8.0, 0.0, 8.0):
            assert game_models.close_finish_prob(sd, gsr, 0.0) == 1.0

    margins = (9.0, 12.0, 17.0, 24.0)
    decays = [game_models.close_finish_prob(sd, 180.0, 0.0) for sd in margins]
    assert all(a > b > 0.0 for a, b in pairwise(decays))
    assert game_models.close_finish_prob(-14.0, 180.0, 0.0) == pytest.approx(
        game_models.close_finish_prob(14.0, 180.0, 0.0)
    )

    p_underdog = game_models.close_finish_prob(10.0, 1100.0, posteam_spread=-6.0)
    p_even = game_models.close_finish_prob(10.0, 1100.0, posteam_spread=0.0)
    p_fav = game_models.close_finish_prob(10.0, 1100.0, posteam_spread=6.0)
    assert 0.0 < p_fav < p_even < p_underdog < 1.0

    for to_before in (0, -1):
        assert game_models.timeout_value_wp(3.0, 900.0, 0.0, to_before) == 0.0
    v1 = game_models.timeout_value_wp(3.0, 900.0, -2.5, timeouts_before=1)
    v2 = game_models.timeout_value_wp(3.0, 900.0, -2.5, timeouts_before=2)
    v3 = game_models.timeout_value_wp(3.0, 900.0, -2.5, timeouts_before=3)
    assert v1 > v2 > v3 > 0.0
    assert v1 / v2 == pytest.approx(1.28)
    assert v3 / v2 == pytest.approx(0.78)


def test_expected_punt_wp_vectorization_true_touchbacks_and_fallbacks(game_models: GameDecisionModels) -> None:
    assert game_models.expected_punt_wp(GameState(0.0, 1200.0, 18, 0.0, 3, 3)) == (
        game_models.expected_punt_wp(GameState(0.0, 1200.0, 30, 0.0, 3, 3))
    )
    assert game_models.expected_punt_wp(GameState(0.0, 1200.0, 95, 0.0, 3, 3)) == (
        game_models.expected_punt_wp(GameState(0.0, 1200.0, 80, 0.0, 3, 3))
    )

    # Verify vectorized expected_punt_wp matches scalar predict_wp average to machine precision
    st = GameState(3.0, 1100.0, 41.0, -2.5, 3, 3)
    vec_res = game_models.expected_punt_wp(st)
    samples = game_models.punt_distributions[41]
    gsr_after, hsr_after = advance_game_clock(st, 6.0)
    scalar_ewp = 1.0 - float(
        np.mean(
            [
                game_models.predict_wp(
                    GameState(-3.0, gsr_after, float(yl), 2.5, 3, 3, 1, 10, st.total_line, hsr_after)
                )
                for yl in samples
            ]
        )
    )
    assert vec_res["ewp"] == pytest.approx(scalar_ewp, abs=1e-12)

    # Distinguish true touchbacks from punts returned/downed at the 20-yd line (opp_yl=80, tb=False)
    returned_to_20 = GameDecisionModels(
        wp_beta=game_models.wp_beta,
        wp_feature_names=game_models.wp_feature_names,
        wp_validation=game_models.wp_validation,
        close_finish_beta=game_models.close_finish_beta,
        late_to_value_wp=game_models.late_to_value_wp,
        punt_distributions={45: np.full(30, 80.0)},
        punt_touchbacks={45: np.zeros(30, dtype=bool)},
        conv_beta=game_models.conv_beta,
        conv_validation=game_models.conv_validation,
    )
    res_ret20 = returned_to_20.expected_punt_wp(GameState(0.0, 1200.0, 45, 0.0, 3, 3))
    assert res_ret20["median_opp_own_yd"] == pytest.approx(20.0)
    assert res_ret20["touchback_pct"] == 0.0

    # Empty fallback
    empty_model = GameDecisionModels(
        wp_beta=game_models.wp_beta,
        wp_feature_names=game_models.wp_feature_names,
        wp_validation=game_models.wp_validation,
        close_finish_beta=game_models.close_finish_beta,
        late_to_value_wp=game_models.late_to_value_wp,
        punt_distributions={},
        punt_touchbacks={},
        conv_beta=game_models.conv_beta,
        conv_validation=game_models.conv_validation,
    )
    empty_res = empty_model.expected_punt_wp(GameState(0.0, 1200.0, 45, 0.0, 3, 3))
    assert empty_res["n_punts"] == 1
    assert empty_res["median_opp_own_yd"] == pytest.approx(15.0)
    assert empty_res["touchback_pct"] == 0.0


def test_predict_fourth_down_conversion_monotonicity(game_models: GameDecisionModels) -> None:
    probs_dist = [game_models.predict_fourth_down_conversion(yd, 40.0) for yd in (1, 2, 4, 8, 15)]
    assert all(0.0 < p < 1.0 for p in probs_dist)
    assert all(a > b for a, b in pairwise(probs_dist))

    probs_total = [game_models.predict_fourth_down_conversion(3, 40.0, total_line=t) for t in (37.0, 45.0, 54.0)]
    assert all(a < b for a, b in pairwise(probs_total))

    probs_spread = [
        game_models.predict_fourth_down_conversion(3, 40.0, posteam_spread=s) for s in (-7.0, 0.0, 7.0)
    ]
    assert all(a < b for a, b in pairwise(probs_spread))


def test_fit_game_decision_models_synthetic_end_to_end(tmp_path: Path) -> None:
    """Exercise DuckDB ingest loader + pure fit_game_decision_models end-to-end on synthetic data."""
    rng = np.random.default_rng(2026)
    write_synthetic_pbp_parquets(tmp_path, rng)
    fourth_downs = build_synthetic_fourth_downs(rng)

    wp_plays, close_finish_plays, late_q4_plays = load_wp_training_datasets(
        start_season=2023, end_season=2024, nflverse_dir=tmp_path
    )
    fitted = fit_game_decision_models(fourth_downs, wp_plays, close_finish_plays, late_q4_plays)

    assert isinstance(fitted, GameDecisionModels)
    assert fitted.wp_beta.shape == (13,)
    assert fitted.wp_beta[7] >= 0.02 - 1e-9
    assert fitted.wp_beta[8] >= -1e-9
    assert fitted.close_finish_beta.shape == (5,)
    assert fitted.late_to_value_wp >= 0.008
    assert fitted.conv_beta.shape == (5,)
    assert len(fitted.punt_distributions) > 0
    assert set(fitted.punt_touchbacks.keys()) == set(fitted.punt_distributions.keys())

    for val in (*fitted.wp_validation.values(), *fitted.conv_validation.values()):
        assert math.isfinite(val)
    assert 0.0 < fitted.predict_wp(GameState(7.0, 900.0, 40.0, 3.0, 3, 2)) < 1.0
    assert 0.0 < fitted.expected_punt_wp(GameState(3.0, 900.0, 42, 0.0, 3, 3))["ewp"] < 1.0
