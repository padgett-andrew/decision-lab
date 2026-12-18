"""Shared deterministic synthetic fixtures for NFL 4th-down offline tests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from decision_lab.studies.nfl_fourth_down.models.kicking import FEATURE_NAMES, HierarchicalKickModel
from decision_lab.studies.nfl_fourth_down.models.physics import (
    STANDARD_DOME_AIR_DENSITY,
    compute_air_density_kg_m3,
    decompose_wind_vectors,
)
from decision_lab.studies.nfl_fourth_down.models.win_prob import WP_FEATURE_NAMES, GameDecisionModels


@dataclass(frozen=True)
class KickRowSpec:
    """Structured synthetic kick row parameters for offline export and explorer tests."""

    game_id: str
    week: int
    play_id: int
    season: int
    posteam: str
    defteam: str
    home_team: str
    qtr: int
    time_str: str
    score_diff: float
    spread_line: float
    total_line: float
    yardline_100: int
    ydstogo: int
    kick_distance: int
    kicker_id: str
    kicker_name: str
    result: str
    is_outdoor: int
    temp_f: float
    wind_mph: float
    wind_dir_deg: float | None = 225.0
    azimuth_deg: float = 0.0
    elevation_ft: float = 640.0
    is_end_of_half: int = 0
    gsr: float = 1100.0
    pto_rem: int = 2
    dto_rem: int = 3
    stadium_name: str = "Lambeau Field"


def make_kick_row(spec: KickRowSpec) -> dict:
    """Convert a `KickRowSpec` into an enriched kicks DataFrame row dictionary."""
    rho = compute_air_density_kg_m3(
        70.0 if spec.is_outdoor == 0 else spec.temp_f,
        48.0 if spec.is_outdoor == 0 else spec.temp_f - 10.0,
        29.92,
        spec.elevation_ft,
    )
    cw, aw = (
        (0.0, 0.0)
        if spec.is_outdoor == 0
        else decompose_wind_vectors(spec.wind_mph, spec.wind_dir_deg, spec.azimuth_deg)
    )
    return {
        "game_id": spec.game_id,
        "week": spec.week,
        "play_id": spec.play_id,
        "game_date": f"{spec.season}-12-13",
        "season": spec.season,
        "posteam": spec.posteam,
        "defteam": spec.defteam,
        "home_team": spec.home_team,
        "qtr": spec.qtr,
        "time": spec.time_str,
        "score_differential": spec.score_diff,
        "spread_line": spec.spread_line,
        "total_line": spec.total_line,
        "yardline_100": spec.yardline_100,
        "ydstogo": spec.ydstogo,
        "kick_distance": spec.kick_distance,
        "posteam_timeouts_remaining": spec.pto_rem,
        "defteam_timeouts_remaining": spec.dto_rem,
        "game_seconds_remaining": spec.gsr,
        "is_end_of_half": spec.is_end_of_half,
        "kicker_player_id": spec.kicker_id,
        "kicker_player_name": spec.kicker_name,
        "field_goal_result": spec.result,
        "made": 1 if spec.result == "made" else 0,
        "is_outdoor": spec.is_outdoor,
        "eff_temp_f": 70.0 if spec.is_outdoor == 0 else spec.temp_f,
        "eff_wind_mph": 0.0 if spec.is_outdoor == 0 else spec.wind_mph,
        "eff_wind_dir_deg": np.nan if spec.is_outdoor == 0 else spec.wind_dir_deg,
        "azimuth_deg": spec.azimuth_deg,
        "elevation_ft": spec.elevation_ft,
        "metar_dwpf": np.nan if spec.is_outdoor == 0 else spec.temp_f - 11.0,
        "metar_alti": 30.10 if spec.is_outdoor == 1 else 29.92,
        "has_precip": 0,
        "air_density_kg_m3": rho,
        "air_density_pct_vs_dome": 100.0 * (rho / STANDARD_DOME_AIR_DENSITY - 1.0),
        "crosswind_mph": cw,
        "axial_wind_mph": aw,
        "metar_matched": 1 if spec.is_outdoor == 1 else 0,
        "weather": "Clear Temp: 31° F, Humidity: 58%, Wind: SW 6 mph",
        "stadium_name": spec.stadium_name,
        "vegas_wp": 0.78,
        "vegas_wpa": -0.05 if spec.result != "made" else 0.04,
        "play_desc": f"{spec.kicker_name} {spec.kick_distance} yard field goal is {spec.result}.",
    }


def make_synthetic_models() -> tuple[HierarchicalKickModel, GameDecisionModels]:
    """Build deterministic realistic synthetic kick and game decision models."""
    kick_beta = np.array(
        [
            1.04491,
            -0.101897,
            0.002885,
            0.039773,
            -0.066869,
            -0.026168,
            -0.076547,
            -0.015488,
            -0.011652,
            -0.07766,
        ],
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


def make_synthetic_kicks_and_fourth_downs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build deterministic enriched kicks and 4th-down tables covering flagship & 2026 explorer."""
    kicks_list: list[dict] = [
        make_kick_row(
            KickRowSpec(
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
            )
        ),
        make_kick_row(
            KickRowSpec(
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
            )
        ),
        make_kick_row(
            KickRowSpec(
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
            )
        ),
        make_kick_row(
            KickRowSpec(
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
            )
        ),
    ]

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
        yl = 35 + (i % 11)
        kicks_list.append(
            make_kick_row(
                KickRowSpec(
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
                    kick_distance=yl + 18,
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
        )

    fourth_downs = pd.DataFrame(
        [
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
