"""Standalone CI-runnable unit tests for export/web_bundle.py helpers and JSON contract."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from decision_lab.studies.nfl_fourth_down.export import web_bundle
from decision_lab.studies.nfl_fourth_down.export.web_bundle import (
    _build_season_2026_explorer,
    _empirical_grid,
    _select_featured_kickers,
    export_web_bundle,
)
from decision_lab.studies.nfl_fourth_down.ingest.metar import (
    STANDARD_DOME_AIR_DENSITY,
    compute_air_density_kg_m3,
    decompose_wind_vectors,
)
from decision_lab.studies.nfl_fourth_down.models.kicking import FEATURE_NAMES, HierarchicalKickModel
from decision_lab.studies.nfl_fourth_down.models.win_prob import WP_FEATURE_NAMES, GameDecisionModels


def _make_synthetic_models() -> tuple[HierarchicalKickModel, GameDecisionModels]:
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
    kicker_meta = pd.DataFrame(
        kickers_data,
        columns=[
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
        ],
    )
    kicker_to_idx = {k: i for i, k in enumerate(kicker_meta["kicker_key"])}
    theta = kicker_meta["theta_mean"].to_numpy(dtype=float)
    n_total = len(kick_beta) + len(theta)
    # Strictly positive-definite covariance matrix with non-zero beta-theta cross-covariances
    p_fixed = len(kick_beta)
    diag_vars = np.concatenate([np.full(p_fixed, 0.004), kicker_meta["theta_sd"].to_numpy() ** 2])
    cov_full = np.diag(diag_vars)
    for k_idx in range(len(theta)):
        cross = np.linspace(-0.00045, 0.00035, p_fixed) * (1.0 - 0.05 * (k_idx % 5))
        cov_full[:p_fixed, p_fixed + k_idx] = cross
        cov_full[p_fixed + k_idx, :p_fixed] = cross
    assert cov_full.shape == (n_total, n_total)
    assert float(np.linalg.eigvalsh(cov_full).min()) > 0.0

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
    punt_tb: dict[int, float] = {}
    for yl in range(30, 81):
        arr = np.clip(rng.normal(loc=min(92.0, 100.0 - yl + 40.0), scale=5.0, size=35), 50.0, 97.0)
        arr[:3] = 80.0
        punt_dists[yl] = arr
        punt_tb[yl] = float(np.mean(arr == 80.0))

    game_models = GameDecisionModels(
        wp_beta=np.array(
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
        ),
        wp_feature_names=list(WP_FEATURE_NAMES),
        wp_validation={
            "test_plays": 400,
            "brier_model": 0.148,
            "brier_nflverse_vegas_wp": 0.147,
            "logloss_model": 0.449,
            "logloss_nflverse_vegas_wp": 0.447,
        },
        close_finish_beta=np.array([3.5919, -0.145149, -1.790733, -1.630255, -0.615252]),
        late_to_value_wp=0.01404,
        punt_distributions=punt_dists,
        punt_touchback_rates=punt_tb,
        conv_beta=np.array([0.911914, -0.081469, -0.50003, 0.596434, 0.142457]),
        conv_validation={
            "test_plays": 120,
            "brier_full": 0.215,
            "brier_dist_only": 0.220,
            "logloss_full": 0.618,
            "logloss_dist_only": 0.625,
        },
    )
    return kick_model, game_models


def _make_kick_row(
    *,
    game_id: str,
    week: int,
    play_id: int,
    season: int,
    posteam: str,
    defteam: str,
    home_team: str,
    qtr: int,
    time_str: str,
    score_diff: float,
    spread_line: float,
    total_line: float,
    yardline_100: int,
    ydstogo: int,
    kick_distance: int,
    kicker_id: str,
    kicker_name: str,
    result: str,
    is_outdoor: int,
    temp_f: float,
    wind_mph: float,
    wind_dir_deg: float | None = 225.0,
    azimuth_deg: float = 0.0,
    elevation_ft: float = 640.0,
    is_end_of_half: int = 0,
    gsr: float = 1100.0,
    pto_rem: int = 2,
    dto_rem: int = 3,
    stadium_name: str = "Lambeau Field",
) -> dict:
    rho = compute_air_density_kg_m3(
        70.0 if is_outdoor == 0 else temp_f,
        48.0 if is_outdoor == 0 else temp_f - 10.0,
        29.92,
        elevation_ft,
    )
    cw, aw = (0.0, 0.0) if is_outdoor == 0 else decompose_wind_vectors(wind_mph, wind_dir_deg, azimuth_deg)
    return {
        "game_id": game_id,
        "week": week,
        "play_id": play_id,
        "game_date": f"{season}-12-13",
        "season": season,
        "posteam": posteam,
        "defteam": defteam,
        "home_team": home_team,
        "qtr": qtr,
        "time": time_str,
        "score_differential": score_diff,
        "spread_line": spread_line,
        "total_line": total_line,
        "yardline_100": yardline_100,
        "ydstogo": ydstogo,
        "kick_distance": kick_distance,
        "posteam_timeouts_remaining": pto_rem,
        "defteam_timeouts_remaining": dto_rem,
        "game_seconds_remaining": gsr,
        "is_end_of_half": is_end_of_half,
        "kicker_player_id": kicker_id,
        "kicker_player_name": kicker_name,
        "field_goal_result": result,
        "made": 1 if result == "made" else 0,
        "is_outdoor": is_outdoor,
        "eff_temp_f": 70.0 if is_outdoor == 0 else temp_f,
        "eff_wind_mph": 0.0 if is_outdoor == 0 else wind_mph,
        "eff_wind_dir_deg": np.nan if is_outdoor == 0 else wind_dir_deg,
        "azimuth_deg": azimuth_deg,
        "elevation_ft": elevation_ft,
        "metar_dwpf": np.nan if is_outdoor == 0 else temp_f - 11.0,
        "metar_alti": 30.10 if is_outdoor == 1 else 29.92,
        "has_precip": 0,
        "air_density_kg_m3": rho,
        "air_density_pct_vs_dome": 100.0 * (rho / STANDARD_DOME_AIR_DENSITY - 1.0),
        "crosswind_mph": cw,
        "axial_wind_mph": aw,
        "metar_matched": 1 if is_outdoor == 1 else 0,
        "weather": "Clear Temp: 31° F, Humidity: 58%, Wind: SW 6 mph",
        "stadium_name": stadium_name,
        "vegas_wp": 0.78,
        "vegas_wpa": -0.05 if result != "made" else 0.04,
        "play_desc": f"{kicker_name} {kick_distance} yard field goal is {result}.",
    }


def _make_synthetic_kicks_and_fourth_downs() -> tuple[pd.DataFrame, pd.DataFrame]:
    kicks_list: list[dict] = [
        # Flagship Packers vs Bills Week 14 2026 59-yd FG
        _make_kick_row(
            game_id="2026_14_BUF_GB",
            week=14,
            play_id=3210,
            season=2026,
            posteam="GB",
            defteam="BUF",
            home_team="GB",
            qtr=3,
            time_str="03:20",
            score_diff=10.0,
            spread_line=-2.5,
            total_line=49.5,
            yardline_100=41,
            ydstogo=11,
            kick_distance=59,
            kicker_id="00-0039901",
            kicker_name="T.Smack",
            result="missed",
            is_outdoor=1,
            temp_f=31.0,
            wind_mph=6.0,
            wind_dir_deg=225.0,
            gsr=1100.0,
            pto_rem=2,
            dto_rem=3,
        ),
        # Second GB kick (must also be retained in explorer)
        _make_kick_row(
            game_id="2026_10_CHI_GB",
            week=10,
            play_id=2105,
            season=2026,
            posteam="GB",
            defteam="CHI",
            home_team="GB",
            qtr=3,
            time_str="08:15",
            score_diff=3.0,
            spread_line=4.5,
            total_line=44.5,
            yardline_100=37,
            ydstogo=9,
            kick_distance=55,
            kicker_id="00-0039901",
            kicker_name="T.Smack",
            result="made",
            is_outdoor=1,
            temp_f=38.0,
            wind_mph=8.0,
            gsr=1395.0,
        ),
        # End-of-half kick (must be filtered OUT of explorer)
        _make_kick_row(
            game_id="2026_11_DET_GB",
            week=11,
            play_id=1999,
            season=2026,
            posteam="GB",
            defteam="DET",
            home_team="GB",
            qtr=2,
            time_str="00:02",
            score_diff=0.0,
            spread_line=1.5,
            total_line=50.5,
            yardline_100=43,
            ydstogo=10,
            kick_distance=61,
            kicker_id="00-0039901",
            kicker_name="T.Smack",
            result="missed",
            is_outdoor=1,
            temp_f=29.0,
            wind_mph=10.0,
            is_end_of_half=1,
            gsr=1802.0,
        ),
        # Pre-2021 kick (must be excluded from _empirical_grid(kicks, 2021))
        _make_kick_row(
            game_id="2020_12_MIN_GB",
            week=12,
            play_id=1100,
            season=2020,
            posteam="GB",
            defteam="MIN",
            home_team="GB",
            qtr=3,
            time_str="07:00",
            score_diff=3.0,
            spread_line=3.0,
            total_line=46.0,
            yardline_100=34,
            ydstogo=7,
            kick_distance=52,
            kicker_id="00-0030009",
            kicker_name="R.Retired",
            result="made",
            is_outdoor=1,
            temp_f=30.0,
            wind_mph=5.0,
            gsr=1320.0,
        ),
    ]

    # Add 36 diverse 2026 gray-zone kicks across teams/weather to exercise worst_20 + best_12 + dedup
    teams = [
        ("DAL", "PHI", "DAL", "00-0030001", "B.Aubrey", 0, 70.0, 0.0, "AT&T Stadium"),
        ("PIT", "BAL", "PIT", "00-0030002", "C.Boswell", 1, 32.0, 12.0, "Acrisure Stadium"),
        ("KC", "DEN", "KC", "00-0030003", "H.Butker", 1, 44.0, 9.0, "Arrowhead Stadium"),
        ("DET", "MIN", "DET", "00-0030006", "J.Bates", 0, 70.0, 0.0, "Ford Field"),
        ("BUF", "NE", "BUF", "00-0030005", "T.Bass", 1, 25.0, 15.0, "Highmark Stadium"),
        ("LAC", "DEN", "LAC", "00-0030007", "C.Dicker", 0, 70.0, 0.0, "SoFi Stadium"),
    ]
    for i in range(36):
        pos, opp, home, kid, kname, is_out, temp, wind, stad = teams[i % len(teams)]
        yl = 35 + (i % 11)  # 35..45 -> kick distances 53..63
        dist = yl + 18
        kicks_list.append(
            _make_kick_row(
                game_id=f"2026_{(i % 15) + 1:02d}_{opp}_{home}",
                week=(i % 15) + 1,
                play_id=500 + i,
                season=2026,
                posteam=pos,
                defteam=opp,
                home_team=home,
                qtr=3 if i % 2 == 0 else 4,
                time_str=f"{(i % 11) + 3:02d}:15",
                score_diff=float(((i % 7) - 3) * 3),
                spread_line=float((i % 5) - 2) * 1.5,
                total_line=46.0,
                yardline_100=yl,
                ydstogo=5 + (i % 8),
                kick_distance=dist,
                kicker_id=kid,
                kicker_name=kname,
                result="made" if (i % 3 != 0) else "missed",
                is_outdoor=is_out,
                temp_f=temp,
                wind_mph=wind,
                gsr=float(400 + (i % 10) * 120),
                stadium_name=stad,
            )
        )

    fourth_downs = pd.DataFrame(
        [
            # Pre-play timeout immediately preceding the flagship 59-yd GB kick
            {
                "season": 2026,
                "week": 14,
                "game_id": "2026_14_BUF_GB",
                "qtr": 3,
                "time": "03:20",
                "timeout": 1,
                "timeout_team": "GB",
                "down": 4,
                "ydstogo": 11,
                "yardline_100": 41,
                "score_differential": 10.0,
                "game_seconds_remaining": 1100.0,
                "play_type": "no_play",
                "is_outdoor": 1,
                "temp_nfl_clean": 31.0,
                "wind_nfl_clean": 6.0,
                "posteam": "GB",
                "defteam": "BUF",
                "field_goal_result": None,
            },
            # Historical cold-weather precedent punt & FG
            {
                "season": 2025,
                "week": 15,
                "game_id": "2025_15_MIN_GB",
                "qtr": 3,
                "time": "06:10",
                "timeout": 0,
                "timeout_team": None,
                "down": 4,
                "ydstogo": 10,
                "yardline_100": 41,
                "score_differential": 10.0,
                "game_seconds_remaining": 1270.0,
                "play_type": "punt",
                "is_outdoor": 1,
                "temp_nfl_clean": 28.0,
                "wind_nfl_clean": 9.0,
                "posteam": "GB",
                "defteam": "MIN",
                "field_goal_result": None,
            },
            {
                "season": 2024,
                "week": 16,
                "game_id": "2024_16_CLE_PIT",
                "qtr": 4,
                "time": "09:40",
                "timeout": 0,
                "timeout_team": None,
                "down": 4,
                "ydstogo": 9,
                "yardline_100": 40,
                "score_differential": 7.0,
                "game_seconds_remaining": 580.0,
                "play_type": "field_goal",
                "is_outdoor": 1,
                "temp_nfl_clean": 34.0,
                "wind_nfl_clean": 7.0,
                "posteam": "PIT",
                "defteam": "CLE",
                "field_goal_result": "missed",
            },
        ]
    )
    return pd.DataFrame(kicks_list), fourth_downs


def test_empirical_grid_buckets_and_season_filter():
    kicks = pd.DataFrame(
        [
            # Pre-2021 kick must be excluded
            {"season": 2020, "kick_distance": 52, "is_outdoor": 0, "eff_temp_f": 70.0, "made": 1},
            # Modern era 2021+ kicks across bands & environments
            {"season": 2021, "kick_distance": 52, "is_outdoor": 0, "eff_temp_f": 70.0, "made": 1},
            {"season": 2023, "kick_distance": 54, "is_outdoor": 0, "eff_temp_f": 70.0, "made": 0},
            {"season": 2024, "kick_distance": 56, "is_outdoor": 1, "eff_temp_f": 62.0, "made": 1},
            {"season": 2025, "kick_distance": 56, "is_outdoor": 1, "eff_temp_f": 42.0, "made": 0},
            {"season": 2026, "kick_distance": 59, "is_outdoor": 1, "eff_temp_f": 31.0, "made": 0},
            {"season": 2026, "kick_distance": 60, "is_outdoor": 1, "eff_temp_f": 28.0, "made": 1},
        ]
    )
    grid = _empirical_grid(kicks, min_season=2021)
    assert len(grid) == 12  # 3 distance bands x 4 environment buckets

    by_key = {(r["distance_band"], r["environment"]): r for r in grid}
    assert by_key[("50–54 yds", "Dome / Closed")] == {
        "distance_band": "50–54 yds",
        "environment": "Dome / Closed",
        "made": 1,
        "attempts": 2,
        "make_pct": 50.0,
    }
    assert by_key[("58–60 yds", "Outdoor <= 35°F")]["attempts"] == 2
    assert by_key[("58–60 yds", "Outdoor <= 35°F")]["make_pct"] == 50.0
    # Empty buckets report make_pct=None
    assert by_key[("58–60 yds", "Dome / Closed")]["attempts"] == 0
    assert by_key[("58–60 yds", "Dome / Closed")]["make_pct"] is None


def test_select_featured_kickers_guarantees_dedup_and_descending_sort():
    kick_model, _ = _make_synthetic_models()
    kickers = _select_featured_kickers(kick_model)

    # First two entries are always league_avg and __new_kicker__
    assert kickers[0]["id"] == "league_avg"
    assert kickers[1]["id"] == "__new_kicker__"
    assert kickers[1]["theta_sd"] == round(kick_model.tau, 4)

    # Deduplicated IDs
    ids = [k["id"] for k in kickers]
    assert len(ids) == len(set(ids))

    # T.Smack and A.Borregales guaranteed present; inactive 2022 kicker excluded
    names = {k["name"] for k in kickers}
    assert "T.Smack" in names
    assert "A.Borregales" in names
    assert "R.Retired" not in names

    # Featured kickers (index 2+) sorted descending by fg_oe_50yd_pct
    oe_vals = [k["fg_oe_50yd_pct"] for k in kickers[2:]]
    assert oe_vals == sorted(oe_vals, reverse=True)

    # Every kicker exports a 10-element cov_beta_theta cross-covariance vector
    assert kickers[0]["cov_beta_theta"] == [0.0] * 10
    assert kickers[1]["cov_beta_theta"] == [0.0] * 10
    for k in kickers[2:]:
        assert len(k["cov_beta_theta"]) == 10
        assert any(v != 0.0 for v in k["cov_beta_theta"])

    # Browser quadratic form x^T cov_fixed x + 2 x^T cov_beta_theta + theta_sd^2 matches Python v^T cov_full v
    smack = next(k for k in kickers if k["name"] == "T.Smack")
    x_row, _, _, _ = kick_model._design_row(
        kick_distance=59.0, is_outdoor=1, temp_f=31.0, wind_mph=6.0, season=2026
    )
    cov_fixed = kick_model.cov_full[:10, :10]
    cov_bt = np.asarray(smack["cov_beta_theta"], dtype=float)
    browser_eta_var = float(x_row @ cov_fixed @ x_row) + 2.0 * float(x_row @ cov_bt) + smack["theta_sd"] ** 2
    py_post = kick_model.predict_posterior(
        kick_distance=59.0, is_outdoor=1, temp_f=31.0, wind_mph=6.0, season=2026, kicker_id=smack["id"]
    )
    assert np.sqrt(browser_eta_var) == pytest.approx(py_post["eta_sd"], rel=1e-4, abs=1e-5)


def test_build_season_2026_explorer_sorting_gb_retention_and_dedup():
    kick_model, game_models = _make_synthetic_models()
    kicks, fourth_downs = _make_synthetic_kicks_and_fourth_downs()

    explorer = _build_season_2026_explorer(kicks, fourth_downs, kick_model, game_models)
    assert len(explorer) >= 20

    # Strictly sorted ascending by ewpa_vs_punt_pct
    ewpas = [row["ewpa_vs_punt_pct"] for row in explorer]
    assert ewpas == sorted(ewpas)

    # Zero duplicate (game_id, qtr, time, kick_distance) keys
    keys = [(r["game_id"], r["qtr"], r["time"], r["kick_distance"]) for r in explorer]
    assert len(keys) == len(set(keys))

    # All eligible non-EOH 2026 GB plays retained; EOH play excluded
    gb_games = {r["game_id"] for r in explorer if r["posteam"] == "GB"}
    assert "2026_14_BUF_GB" in gb_games
    assert "2026_10_CHI_GB" in gb_games
    assert "2026_11_DET_GB" not in gb_games

    # Pre-play timeout on flagship play detected with positive timeout cost
    flagship_row = next(r for r in explorer if r["game_id"] == "2026_14_BUF_GB")
    assert flagship_row["burned_to"] is True
    assert flagship_row["timeout_cost_pct"] > 0.0


def test_export_web_bundle_end_to_end_contract_and_strict_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    kick_model, game_models = _make_synthetic_models()
    kicks, fourth_downs = _make_synthetic_kicks_and_fourth_downs()

    artifacts_dir = tmp_path / "artifacts"
    processed_dir = tmp_path / "processed"
    artifacts_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)

    with (artifacts_dir / "models.pkl").open("wb") as f:
        pickle.dump({"kick_model": kick_model, "game_models": game_models}, f)
    kicks.to_parquet(processed_dir / "kicks_enriched.parquet", index=False)
    fourth_downs.to_parquet(processed_dir / "fourth_downs.parquet", index=False)

    monkeypatch.setattr(web_bundle, "ARTIFACTS_DIR", artifacts_dir)
    monkeypatch.setattr(web_bundle, "PROCESSED_DIR", processed_dir)

    out_path = tmp_path / "out" / "bundle.json"
    written = export_web_bundle(out_path)
    assert written == out_path
    assert out_path.exists()
    assert out_path.stat().st_size < 250_000

    # Strict JSON finiteness: reject NaN, Infinity, -Infinity
    def _reject_non_finite(token: str) -> None:
        raise ValueError(f"Non-finite JSON constant encountered: {token}")

    data = json.loads(out_path.read_text(encoding="utf-8"), parse_constant=_reject_non_finite)

    # All 5 required top-level sections
    assert set(data.keys()) == {
        "meta",
        "flagship",
        "validation",
        "interactive",
        "season_2026_explorer",
    }
    assert data["flagship"]["game_id"] == "2026_14_BUF_GB"
    assert data["meta"]["standard_dome_air_density"] == STANDARD_DOME_AIR_DENSITY

    # Interactive model vector lengths & shapes
    inter = data["interactive"]
    assert len(inter["kick_beta"]) == 10
    assert len(inter["kick_cov_fixed"]) == 10
    assert all(len(row) == 10 for row in inter["kick_cov_fixed"])
    assert len(inter["wp_beta"]) == 13
    assert len(inter["close_finish_beta"]) == 5
    assert len(inter["conv_beta"]) == 5
    assert inter["late_to_value_wp"] >= 0.008

    # punt_lookup covers exact yardlines "30".."60" with 19 monotonic quantiles each
    punt_lookup = inter["punt_lookup"]
    assert set(punt_lookup.keys()) == {str(y) for y in range(30, 61)}
    for yl_key, entry in punt_lookup.items():
        qs = entry["opp_yl100_quantiles"]
        assert len(qs) == 19, f"Expected 19 quantiles for yardline {yl_key}"
        assert all(a <= b for a, b in zip(qs, qs[1:])), f"Non-monotonic quantiles at {yl_key}"


def test_export_web_bundle_raises_when_models_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(web_bundle, "ARTIFACTS_DIR", tmp_path / "missing_artifacts")
    with pytest.raises(FileNotFoundError, match=r"models\.pkl"):
        export_web_bundle(tmp_path / "bundle.json")
