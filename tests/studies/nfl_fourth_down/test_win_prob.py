"""Standalone CI-runnable unit tests for Win Probability, Timeout Value, Punt, and 4th-Down models."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from decision_lab.studies.nfl_fourth_down.models import win_prob
from decision_lab.studies.nfl_fourth_down.models.win_prob import (
    WP_FEATURE_NAMES,
    GameDecisionModels,
    _build_wp_features_array,
    _build_wp_features_single,
    fit_game_decision_models,
)

# Realistic fitted parameter vectors matching the 13-feature WP, 5-feature close-finish,
# and 5-feature 4th-down conversion specifications.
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
REALISTIC_CLOSE_FINISH_BETA = np.array(
    [3.5919, -0.145149, -1.790733, -1.630255, -0.615252],
    dtype=float,
)
REALISTIC_CONV_BETA = np.array(
    [0.911914, -0.081469, -0.50003, 0.596434, 0.142457],
    dtype=float,
)


def _make_punt_distributions() -> tuple[dict[int, np.ndarray], dict[int, float]]:
    rng = np.random.default_rng(123)
    dists: dict[int, np.ndarray] = {}
    tb_rates: dict[int, float] = {}
    for yl in range(30, 81):
        net_punt = rng.normal(loc=41.0, scale=6.0, size=40)
        raw_opp_yl = 100.0 - (yl - net_punt)
        # Punts into the endzone result in touchback (opp starts own 20 -> opp_yl100=80)
        opp_yl = np.where(raw_opp_yl >= 100.0, 80.0, np.clip(raw_opp_yl, 5.0, 98.0))
        dists[yl] = opp_yl
        tb_rates[yl] = float(np.mean(opp_yl == 80.0))
    return dists, tb_rates


@pytest.fixture(scope="module")
def game_models() -> GameDecisionModels:
    punt_dists, punt_tb = _make_punt_distributions()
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
        punt_touchback_rates=punt_tb,
        conv_beta=REALISTIC_CONV_BETA.copy(),
        conv_validation={
            "test_plays": 250,
            "brier_full": 0.215,
            "brier_dist_only": 0.219,
            "logloss_full": 0.618,
            "logloss_dist_only": 0.625,
        },
    )


def test_wp_feature_exports_and_single_array_parity():
    assert len(WP_FEATURE_NAMES) == 13
    single = _build_wp_features_single(
        score_diff=7.0,
        gsr=900.0,
        yardline_100=35.0,
        posteam_spread=-2.5,
        posteam_timeouts=3,
        defteam_timeouts=2,
        down=2,
        ydstogo=8,
        total_line=48.5,
        half_seconds_remaining=900.0,
    )
    arr = _build_wp_features_array(
        np.array([7.0]),
        np.array([900.0]),
        np.array([35.0]),
        np.array([-2.5]),
        np.array([3.0]),
        np.array([2.0]),
        np.array([2.0]),
        np.array([8.0]),
        np.array([48.5]),
        np.array([900.0]),
    )
    assert single.shape == (13,)
    assert arr.shape == (1, 13)
    np.testing.assert_allclose(single, arr[0], rtol=0, atol=1e-12)


def test_predict_wp_strict_bounds_across_extreme_states(game_models: GameDecisionModels):
    for score_diff in (-40.0, -14.0, 0.0, 14.0, 40.0):
        for gsr in (1.0, 60.0, 900.0, 1800.0, 3600.0):
            for yl in (1.0, 25.0, 50.0, 75.0, 99.0):
                for down in (1, 2, 3, 4):
                    for ydstogo in (1, 10, 30):
                        wp = game_models.predict_wp(
                            score_diff=score_diff,
                            game_seconds_remaining=gsr,
                            yardline_100=yl,
                            posteam_spread=0.0,
                            posteam_timeouts=2,
                            defteam_timeouts=2,
                            down=down,
                            ydstogo=ydstogo,
                        )
                        assert math.isfinite(wp)
                        assert 0.0 < wp < 1.0


def test_predict_wp_monotonicity_and_late_clock_amplification(game_models: GameDecisionModels):
    # 1. Strict monotonicity in score_diff
    wps_score = [
        game_models.predict_wp(sd, 1200.0, 50.0, 0.0, 3, 3) for sd in (-21, -7, 0, 7, 21)
    ]
    assert all(a < b for a, b in zip(wps_score, wps_score[1:]))

    # 2. Strict monotonicity in yardline_100 (closer to opponent goal line -> higher WP)
    wps_field = [
        game_models.predict_wp(0.0, 1200.0, yl, 0.0, 3, 3) for yl in (90.0, 70.0, 50.0, 30.0, 10.0)
    ]
    assert all(a < b for a, b in zip(wps_field, wps_field[1:]))

    # 3. Strict monotonicity in posteam_spread
    wps_spread = [
        game_models.predict_wp(0.0, 2400.0, 50.0, sp, 3, 3) for sp in (-10.0, -3.5, 0.0, 3.5, 10.0)
    ]
    assert all(a < b for a, b in zip(wps_spread, wps_spread[1:]))

    # 4. Strict monotonicity in posteam_timeouts during 2nd-half close games
    for gsr in (600.0, 150.0):
        wps_to = [
            game_models.predict_wp(0.0, gsr, 50.0, 0.0, pto, 2) for pto in (0, 1, 2, 3)
        ]
        assert all(a < b for a, b in zip(wps_to, wps_to[1:]))

    # 5. Late-clock lead amplification: +7 lead is much safer with 120s left than 2400s left
    wp_lead_late = game_models.predict_wp(7.0, 120.0, 50.0, 0.0, 2, 2)
    wp_lead_mid = game_models.predict_wp(7.0, 900.0, 50.0, 0.0, 2, 2)
    wp_lead_early = game_models.predict_wp(7.0, 2400.0, 50.0, 0.0, 2, 2)
    assert wp_lead_late > wp_lead_mid > wp_lead_early

    # Symmetric deficit amplification: -7 deficit is worse late than early
    wp_trail_late = game_models.predict_wp(-7.0, 120.0, 50.0, 0.0, 2, 2)
    wp_trail_early = game_models.predict_wp(-7.0, 2400.0, 50.0, 0.0, 2, 2)
    assert wp_trail_late < wp_trail_early


def test_half_seconds_remaining_derivation_and_override(game_models: GameDecisionModels):
    # At gsr=1801, default hsr = 1801 - 1800 = 1s (<=120s -> triggers two_min_scoring_fp)
    # At gsr=1800, default hsr = 1800s (>120s -> two_min_scoring_fp == 0)
    x_1801 = _build_wp_features_single(0.0, 1801.0, 25.0, 0.0, 3, 3, 1, 10)
    x_1800 = _build_wp_features_single(0.0, 1800.0, 25.0, 0.0, 3, 3, 1, 10)
    two_min_idx = WP_FEATURE_NAMES.index("two_min_scoring_fp")
    assert x_1801[two_min_idx] == pytest.approx(0.5)  # (50 - 25) / 50
    assert x_1800[two_min_idx] == 0.0

    # Explicit override disables the 2-minute term at gsr=1801 and enables it at gsr=1800
    x_1801_override = _build_wp_features_single(
        0.0, 1801.0, 25.0, 0.0, 3, 3, 1, 10, half_seconds_remaining=1800.0
    )
    x_1800_override = _build_wp_features_single(
        0.0, 1800.0, 25.0, 0.0, 3, 3, 1, 10, half_seconds_remaining=60.0
    )
    assert x_1801_override[two_min_idx] == 0.0
    assert x_1800_override[two_min_idx] == pytest.approx(0.5)

    # End-to-end predict_wp reflects the override cleanly
    wp_1801_default = game_models.predict_wp(0.0, 1801.0, 25.0, 0.0, 3, 3)
    wp_1801_overridden = game_models.predict_wp(
        0.0, 1801.0, 25.0, 0.0, 3, 3, half_seconds_remaining=1800.0
    )
    wp_1800_default = game_models.predict_wp(0.0, 1800.0, 25.0, 0.0, 3, 3)
    wp_1800_overridden = game_models.predict_wp(
        0.0, 1800.0, 25.0, 0.0, 3, 3, half_seconds_remaining=60.0
    )
    assert wp_1801_default > wp_1801_overridden
    assert wp_1800_overridden > wp_1800_default


def test_close_finish_prob_boundary_states_and_underdog_leader(game_models: GameDecisionModels):
    # First half: always exact 0.0
    for gsr in (1801.0, 2400.0, 3600.0):
        assert game_models.close_finish_prob(0.0, gsr, 0.0) == 0.0
        assert game_models.close_finish_prob(10.0, gsr, -3.5) == 0.0

    # Final 4 minutes within one score (<= 8 pts): always exact 1.0
    for gsr in (240.0, 120.0, 15.0):
        for sd in (-8.0, -3.0, 0.0, 4.0, 8.0):
            assert game_models.close_finish_prob(sd, gsr, 0.0) == 1.0

    # Final 4 minutes beyond 8 pts: smooth exponential decay exp(-(|score_diff| - 8) / 5)
    decays = [game_models.close_finish_prob(sd, 180.0, 0.0) for sd in (9.0, 12.0, 17.0, 24.0)]
    assert all(a > b > 0.0 for a, b in zip(decays, decays[1:]))
    for sd, val in zip((9.0, 12.0, 17.0, 24.0), decays):
        assert val == pytest.approx(math.exp(-((abs(sd) - 8.0) / 5.0)))
    # Symmetry in score_diff sign in final 4 min
    assert game_models.close_finish_prob(-14.0, 180.0, 0.0) == pytest.approx(
        game_models.close_finish_prob(14.0, 180.0, 0.0)
    )

    # Underdog leader (score_diff > 0, posteam_spread < 0) has higher close-finish risk
    # than a favorite leader (score_diff > 0, posteam_spread > 0)
    p_underdog_lead = game_models.close_finish_prob(10.0, 1100.0, posteam_spread=-6.0)
    p_even_lead = game_models.close_finish_prob(10.0, 1100.0, posteam_spread=0.0)
    p_fav_lead = game_models.close_finish_prob(10.0, 1100.0, posteam_spread=6.0)
    assert 0.0 < p_fav_lead < p_even_lead < p_underdog_lead < 1.0


def test_timeout_value_wp_invariants(game_models: GameDecisionModels):
    # Zero when timeouts_before <= 0
    for to_before in (0, -1):
        assert game_models.timeout_value_wp(3.0, 900.0, 45.0, 0.0, to_before, 3) == 0.0

    # Zero in 1st half (gsr > 1800)
    for gsr in (1801.0, 2700.0, 3500.0):
        assert game_models.timeout_value_wp(3.0, gsr, 45.0, 0.0, 3, 3) == 0.0

    # Strict diminishing marginal utility: TO(1) > TO(2) > TO(3) > 0
    v1 = game_models.timeout_value_wp(3.0, 900.0, 45.0, -2.5, timeouts_before=1, defteam_timeouts=3)
    v2 = game_models.timeout_value_wp(3.0, 900.0, 45.0, -2.5, timeouts_before=2, defteam_timeouts=3)
    v3 = game_models.timeout_value_wp(3.0, 900.0, 45.0, -2.5, timeouts_before=3, defteam_timeouts=3)
    assert v1 > v2 > v3 > 0.0
    assert v1 / v2 == pytest.approx(1.28)
    assert v3 / v2 == pytest.approx(0.78)


def test_expected_punt_wp_clamping_pooling_and_empty_fallback(game_models: GameDecisionModels):
    # Yardline clamping: <30 clamps to 30, >80 clamps to 80
    p_low = game_models.expected_punt_wp(0.0, 1200.0, 18, 0.0, 3, 3)
    p_30 = game_models.expected_punt_wp(0.0, 1200.0, 30, 0.0, 3, 3)
    assert p_low == p_30

    p_high = game_models.expected_punt_wp(0.0, 1200.0, 95, 0.0, 3, 3)
    p_80 = game_models.expected_punt_wp(0.0, 1200.0, 80, 0.0, 3, 3)
    assert p_high == p_80

    # Sparse pooling fallback (<25 samples pulls +-2 yardlines)
    sparse_model = GameDecisionModels(
        wp_beta=game_models.wp_beta,
        wp_feature_names=game_models.wp_feature_names,
        wp_validation=game_models.wp_validation,
        close_finish_beta=game_models.close_finish_beta,
        late_to_value_wp=game_models.late_to_value_wp,
        punt_distributions={
            43: np.full(10, 82.0),
            44: np.full(10, 84.0),
            45: np.full(5, 86.0),  # <25 triggers +-2 pooling -> 5+10+10+10+10 = 45 samples
            46: np.full(10, 88.0),
            47: np.full(10, 90.0),
            55: np.full(30, 92.0),  # >=25 uses exact yardline only
        },
        punt_touchback_rates={},
        conv_beta=game_models.conv_beta,
        conv_validation=game_models.conv_validation,
    )
    pooled_res = sparse_model.expected_punt_wp(0.0, 1200.0, 45, 0.0, 3, 3)
    exact_res = sparse_model.expected_punt_wp(0.0, 1200.0, 55, 0.0, 3, 3)
    assert pooled_res["n_punts"] == 45
    assert exact_res["n_punts"] == 30

    # Empty punt_distributions fallback -> single synthetic landing at opp_yl100 = 85.0 (own 15)
    empty_model = GameDecisionModels(
        wp_beta=game_models.wp_beta,
        wp_feature_names=game_models.wp_feature_names,
        wp_validation=game_models.wp_validation,
        close_finish_beta=game_models.close_finish_beta,
        late_to_value_wp=game_models.late_to_value_wp,
        punt_distributions={},
        punt_touchback_rates={},
        conv_beta=game_models.conv_beta,
        conv_validation=game_models.conv_validation,
    )
    empty_res = empty_model.expected_punt_wp(0.0, 1200.0, 45, 0.0, 3, 3)
    assert empty_res["n_punts"] == 1
    assert empty_res["median_opp_own_yd"] == pytest.approx(15.0)
    assert empty_res["mean_opp_own_yd"] == pytest.approx(15.0)
    assert empty_res["touchback_pct"] == 0.0
    assert 0.0 < empty_res["ewp"] < 1.0


def test_predict_fourth_down_conversion_monotonicity(game_models: GameDecisionModels):
    # Strictly decreases with ydstogo
    probs_dist = [
        game_models.predict_fourth_down_conversion(yd, 40.0, posteam_spread=0.0, total_line=45.0)
        for yd in (1, 2, 4, 8, 15)
    ]
    assert all(0.0 < p < 1.0 for p in probs_dist)
    assert all(a > b for a, b in zip(probs_dist, probs_dist[1:]))

    # Strictly increases with Vegas implied points (via both total_line and posteam_spread)
    probs_total = [
        game_models.predict_fourth_down_conversion(3, 40.0, posteam_spread=0.0, total_line=tot)
        for tot in (37.0, 45.0, 54.0)
    ]
    assert all(a < b for a, b in zip(probs_total, probs_total[1:]))

    probs_spread = [
        game_models.predict_fourth_down_conversion(3, 40.0, posteam_spread=sp, total_line=45.0)
        for sp in (-7.0, 0.0, 7.0)
    ]
    assert all(a < b for a, b in zip(probs_spread, probs_spread[1:]))


def test_fit_game_decision_models_synthetic_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Exercise fit_game_decision_models + wp_fitting helpers end-to-end on synthetic data."""
    rng = np.random.default_rng(2026)

    for season in (2023, 2024):
        rows: list[dict] = []
        for g in range(40):
            game_id = f"{season}_01_AWY_HOM_{g:02d}"
            spread_line = float(rng.uniform(-9.5, 9.5))
            total_line = float(rng.uniform(39.0, 52.0))
            is_close_game = (g % 2) == 0
            # Late Q4 score differential determines both close-finish indicator and winner
            late_diff = float(rng.integers(-7, 8)) if is_close_game else float(
                rng.choice([-18, -14, 14, 18])
            )
            if late_diff == 0.0:
                late_diff = 3.0 if (g % 4 == 0) else -3.0
            result = int(late_diff)

            # Mix of Q1-Q3 regular plays + Q3-Q4 reachability plays + final-4-min 1st&10 plays
            play_specs = [
                (1, 3200.0, 1400.0, 1, 10),
                (2, 2200.0, 400.0, 2, 7),
                (3, 1400.0, 1400.0, 1, 10),
                (3, 1050.0, 1050.0, 3, 6),
                (4, 600.0, 600.0, 2, 8),
                (4, 360.0, 360.0, 4, 3),
                (4, 180.0, 180.0, 1, 10),
                (4, 110.0, 110.0, 1, 10),
            ]
            for idx, (qtr, gsr, hsr, down, ydstogo) in enumerate(play_specs):
                home_pos = (idx + g) % 2 == 0
                posteam = "HOM" if home_pos else "AWY"
                posteam_sp = spread_line if home_pos else -spread_line
                if gsr <= 240.0:
                    sdiff = late_diff if home_pos else -late_diff
                else:
                    noise = float(rng.normal(0.0, 4.0))
                    sdiff = round((late_diff if home_pos else -late_diff) * 0.7 + noise)
                yl = float(rng.integers(15, 85))
                pto = int(rng.integers(0, 4))
                dto = int(rng.integers(0, 4))
                # Realistic vegas_wp correlated with score_diff, spread, field pos, and timeouts
                logit_vwp = (
                    0.18 * sdiff
                    + 0.06 * posteam_sp
                    + 0.015 * (50.0 - yl)
                    + 0.08 * (pto - dto)
                )
                vwp = float(np.clip(expit(logit_vwp), 0.02, 0.98))
                rows.append(
                    {
                        "game_id": game_id,
                        "season": season,
                        "qtr": qtr,
                        "game_seconds_remaining": gsr,
                        "half_seconds_remaining": hsr,
                        "posteam": posteam,
                        "home_team": "HOM",
                        "away_team": "AWY",
                        "spread_line": spread_line,
                        "total_line": total_line,
                        "score_differential": float(sdiff),
                        "yardline_100": yl,
                        "posteam_timeouts_remaining": pto,
                        "defteam_timeouts_remaining": dto,
                        "down": down,
                        "ydstogo": ydstogo,
                        "result": result,
                        "vegas_wp": vwp,
                    }
                )
        pd.DataFrame(rows).to_parquet(tmp_path / f"play_by_play_{season}.parquet", index=False)

    # Build synthetic fourth_downs covering punts + 4th-down go-for-it attempts in 2023 & 2024
    fd_rows: list[dict] = []
    for season in (2023, 2024):
        for yl in range(32, 76, 2):
            for _ in range(4):
                kick_dist = float(rng.normal(44.0, 4.0))
                is_tb = 1 if (yl - kick_dist) <= 0 else 0
                fd_rows.append(
                    {
                        "season": season,
                        "down": 4,
                        "play_type": "punt",
                        "kick_distance": kick_dist,
                        "punt_blocked": 0,
                        "touchback": is_tb,
                        "return_yards": 0.0 if is_tb else float(rng.uniform(0.0, 10.0)),
                        "yardline_100": float(yl),
                        "first_down": np.nan,
                        "ydstogo": 10,
                        "posteam": "HOM",
                        "home_team": "HOM",
                        "spread_line": 0.0,
                        "total_line": 45.0,
                    }
                )
        for _ in range(80):
            ydstogo = int(rng.integers(1, 13))
            yl = float(rng.integers(10, 65))
            sp = float(rng.uniform(-7.0, 7.0))
            tot = float(rng.uniform(38.0, 54.0))
            implied_pts = 0.5 * (tot + sp)
            p_conv = float(
                expit(1.0 - 0.25 * ydstogo + 0.15 * ((implied_pts - 22.5) / 5.0))
            )
            fd_rows.append(
                {
                    "season": season,
                    "down": 4,
                    "play_type": str(rng.choice(["pass", "run"])),
                    "kick_distance": np.nan,
                    "punt_blocked": 0,
                    "touchback": 0,
                    "return_yards": 0.0,
                    "yardline_100": yl,
                    "first_down": float(rng.binomial(1, p_conv)),
                    "ydstogo": ydstogo,
                    "posteam": "HOM",
                    "home_team": "HOM",
                    "spread_line": sp,
                    "total_line": tot,
                }
            )
    fourth_downs = pd.DataFrame(fd_rows)

    monkeypatch.setattr(win_prob, "NFLVERSE_DIR", tmp_path)
    fitted = fit_game_decision_models(fourth_downs, start_season=2023, end_season=2024)

    assert isinstance(fitted, GameDecisionModels)
    assert fitted.wp_beta.shape == (13,)
    assert fitted.wp_feature_names == WP_FEATURE_NAMES
    # Constrained non-negative timeout equity bounds hold
    assert fitted.wp_beta[7] >= 0.02 - 1e-9
    assert fitted.wp_beta[8] >= -1e-9
    assert fitted.close_finish_beta.shape == (5,)
    assert fitted.late_to_value_wp >= 0.008
    assert fitted.conv_beta.shape == (5,)
    assert len(fitted.punt_distributions) > 0
    assert len(fitted.punt_touchback_rates) == len(fitted.punt_distributions)

    for key, val in fitted.wp_validation.items():
        assert math.isfinite(val), f"Non-finite wp_validation[{key}]={val}"
    assert fitted.wp_validation["test_plays"] > 0
    assert 0.0 < fitted.wp_validation["brier_model"] < 0.5

    for key, val in fitted.conv_validation.items():
        assert math.isfinite(val), f"Non-finite conv_validation[{key}]={val}"
    assert fitted.conv_validation["test_plays"] > 0
    assert 0.0 < fitted.conv_validation["brier_full"] < 0.5

    # Predictions from freshly fitted synthetic bundle are finite and well-bounded
    wp_val = fitted.predict_wp(7.0, 900.0, 40.0, 3.0, 3, 2)
    assert 0.0 < wp_val < 1.0
    assert 0.0 < fitted.predict_fourth_down_conversion(3, 40.0, 3.0, 48.0) < 1.0
    punt_res = fitted.expected_punt_wp(3.0, 900.0, 42, 0.0, 3, 3)
    assert 0.0 < punt_res["ewp"] < 1.0
