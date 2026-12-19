"""Deterministic synthetic enriched kicks and 4th-down tables for explorer & bundle export tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from decision_lab.studies.nfl_fourth_down.models.physics import (
    STANDARD_DOME_AIR_DENSITY,
    compute_air_density_kg_m3,
    decompose_wind_vectors,
)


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


def make_kick_row(spec: KickRowSpec) -> dict[str, Any]:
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


def _make_fd_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "season": 2026,
        "week": 14,
        "game_id": "2026_14_BUF_GB",
        "qtr": 3,
        "time": "03:20",
        "timeout": 0,
        "timeout_team": None,
        "down": 4,
        "ydstogo": 10,
        "yardline_100": 41,
        "score_differential": 10.0,
        "game_seconds_remaining": 1100.0,
        "play_type": "punt",
        "is_outdoor": 1,
        "temp_nfl_clean": 31.0,
        "wind_nfl_clean": 6.0,
        "posteam": "GB",
        "defteam": "BUF",
        "field_goal_result": None,
    }
    row.update(overrides)
    return row


def make_synthetic_kicks_and_fourth_downs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build deterministic enriched kicks and 4th-down tables covering flagship & 2026 explorer."""
    featured = [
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
        ),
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
        ),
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
        ),
        KickRowSpec(
            game_id="2025_08_MIN_GB",
            week=8,
            play_id=1200,
            season=2025,
            posteam="GB",
            defteam="MIN",
            home_team="GB",
            qtr=3,
            time_str="07:00",
            score_diff=3.0,
            spread_line=3.0,
            total_line=46.0,
            yardline_100=35,
            ydstogo=7,
            kick_distance=53,
            kicker_id="00-0039901",
            kicker_name="T.Smack",
            result="made",
            is_outdoor=1,
            temp_f=45.0,
            wind_mph=5.0,
            gsr=1320.0,
        ),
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
        ),
    ]
    kicks_list: list[dict[str, Any]] = [make_kick_row(spec) for spec in featured]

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
        spec = KickRowSpec(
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
        kicks_list.append(make_kick_row(spec))

    fourth_downs = pd.DataFrame(
        [
            _make_fd_row(timeout=1, timeout_team="GB", ydstogo=11, play_type="no_play"),
            _make_fd_row(
                season=2025,
                week=15,
                game_id="2025_15_MIN_GB",
                time="06:10",
                game_seconds_remaining=1270.0,
                temp_nfl_clean=28.0,
                wind_nfl_clean=9.0,
                defteam="MIN",
            ),
            _make_fd_row(
                season=2024,
                week=16,
                game_id="2024_16_CLE_PIT",
                qtr=4,
                time="09:40",
                ydstogo=9,
                yardline_100=40,
                score_differential=7.0,
                game_seconds_remaining=580.0,
                play_type="field_goal",
                temp_nfl_clean=34.0,
                wind_nfl_clean=7.0,
                posteam="PIT",
                defteam="CLE",
                field_goal_result="missed",
            ),
        ]
    )
    return pd.DataFrame(kicks_list), fourth_downs
