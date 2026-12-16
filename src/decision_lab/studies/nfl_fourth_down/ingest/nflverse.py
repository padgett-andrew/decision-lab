"""Download and normalize nflverse play-by-play data (2016–2026)."""

from __future__ import annotations

import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import pandas as pd

from decision_lab.studies.nfl_fourth_down.config import (
    END_SEASON,
    NFLVERSE_DIR,
    NFLVERSE_PBP_URL,
    PROCESSED_DIR,
    STADIUMS_PATH,
    START_SEASON,
    ensure_dirs,
)

COMPASS_TO_DEG: dict[str, float] = {
    "N": 0.0,
    "NNE": 22.5,
    "NE": 45.0,
    "ENE": 67.5,
    "E": 90.0,
    "ESE": 112.5,
    "SE": 135.0,
    "SSE": 157.5,
    "S": 180.0,
    "SSW": 202.5,
    "SW": 225.0,
    "WSW": 247.5,
    "W": 270.0,
    "WNW": 292.5,
    "NW": 315.0,
    "NNW": 337.5,
}


def parse_weather_string(weather: str | None) -> dict[str, float | None]:
    """Extract temperature (F), humidity (%), wind speed (mph), and direction (deg) from nflverse weather text."""
    result: dict[str, float | None] = {
        "parsed_temp_f": None,
        "parsed_humidity_pct": None,
        "parsed_wind_mph": None,
        "parsed_wind_dir_deg": None,
    }
    if not isinstance(weather, str) or not weather.strip():
        return result

    temp_m = re.search(r"Temp:\s*(-?\d+(?:\.\d+)?)", weather, re.IGNORECASE)
    if temp_m:
        result["parsed_temp_f"] = float(temp_m.group(1))

    hum_m = re.search(r"Humidity:\s*(\d+(?:\.\d+)?)\s*%", weather, re.IGNORECASE)
    if hum_m:
        result["parsed_humidity_pct"] = float(hum_m.group(1))

    wind_m = re.search(
        r"Wind:\s*(?:([NSEW]{1,3})\s+)?(\d+(?:\.\d+)?)\s*mph", weather, re.IGNORECASE
    )
    if wind_m:
        compass = wind_m.group(1)
        if compass and compass.upper() in COMPASS_TO_DEG:
            result["parsed_wind_dir_deg"] = COMPASS_TO_DEG[compass.upper()]
        result["parsed_wind_mph"] = float(wind_m.group(2))
    elif re.search(r"Wind:\s*calm", weather, re.IGNORECASE):
        result["parsed_wind_mph"] = 0.0

    return result


def download_season(season: int, force: bool = False) -> Path:
    ensure_dirs()
    dest = NFLVERSE_DIR / f"play_by_play_{season}.parquet"
    if dest.exists() and dest.stat().st_size > 1_000_000 and not force:
        return dest
    url = NFLVERSE_PBP_URL.format(season=season)
    urllib.request.urlretrieve(url, dest)
    return dest


def download_all_seasons(
    start_season: int = START_SEASON,
    end_season: int = END_SEASON,
    force: bool = False,
) -> list[Path]:
    seasons = list(range(start_season, end_season + 1))
    with ThreadPoolExecutor(max_workers=6) as executor:
        return list(executor.map(lambda s: download_season(s, force=force), seasons))


def load_stadiums() -> dict[str, dict]:
    with STADIUMS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_base_tables(
    start_season: int = START_SEASON,
    end_season: int = END_SEASON,
) -> tuple[Path, Path]:
    """Extract normalized kicks and 4th-down tables from cached nflverse parquet files."""
    ensure_dirs()
    download_all_seasons(start_season, end_season)
    stadiums = load_stadiums()
    con = duckdb.connect()

    parquet_files = [
        str(NFLVERSE_DIR / f"play_by_play_{s}.parquet")
        for s in range(start_season, end_season + 1)
    ]
    files_sql = "[" + ", ".join(f"'{p}'" for p in parquet_files) + "]"

    # 1. Field goals table
    kicks = con.execute(
        f"""
        SELECT
            season,
            week,
            game_id,
            game_date,
            start_time,
            time_of_day,
            play_id,
            home_team,
            away_team,
            posteam,
            defteam,
            kicker_player_id,
            kicker_player_name,
            kick_distance,
            field_goal_result,
            CASE WHEN field_goal_result = 'made' THEN 1 ELSE 0 END AS made,
            roof,
            surface,
            temp,
            wind,
            weather,
            spread_line,
            total_line,
            qtr,
            time,
            half_seconds_remaining,
            game_seconds_remaining,
            posteam_score,
            defteam_score,
            score_differential,
            posteam_timeouts_remaining,
            defteam_timeouts_remaining,
            yardline_100,
            down,
            ydstogo,
            ep,
            epa,
            wp,
            vegas_wp,
            wpa,
            vegas_wpa,
            "desc" AS play_desc
        FROM read_parquet({files_sql}, union_by_name=true)
        WHERE play_type = 'field_goal'
          AND field_goal_result IN ('made', 'missed', 'blocked')
          AND kick_distance IS NOT NULL
        ORDER BY season, week, game_id, play_id
        """
    ).df()

    # Clean weather strings & attach stadium metadata
    parsed = kicks["weather"].apply(parse_weather_string).apply(pd.Series)
    kicks = pd.concat([kicks, parsed], axis=1)

    kicks["is_outdoor"] = (~kicks["roof"].isin(["dome", "closed"])).astype(int)
    kicks["temp_nfl_clean"] = kicks["temp"].combine_first(kicks["parsed_temp_f"])
    kicks["wind_nfl_clean"] = kicks["wind"].combine_first(kicks["parsed_wind_mph"])
    kicks["is_end_of_half"] = (kicks["half_seconds_remaining"].fillna(999) <= 25).astype(int)

    # Stadium metadata lookup
    def get_stad(team: str, key: str, default):
        return stadiums.get(team, {}).get(key, default)

    kicks["stadium_name"] = kicks["home_team"].map(lambda t: get_stad(t, "stadium", t))
    kicks["metar_station"] = kicks["home_team"].map(lambda t: get_stad(t, "station", None))
    kicks["elevation_ft"] = kicks["home_team"].map(lambda t: float(get_stad(t, "elevation_ft", 500)))
    kicks["azimuth_deg"] = kicks["home_team"].map(lambda t: float(get_stad(t, "azimuth_deg", 0)))
    kicks["stadium_tz"] = kicks["home_team"].map(lambda t: get_stad(t, "tz", "America/New_York"))

    # Also build 4th-down decision table (including punts, FGs, go-for-it)
    fourth_downs = con.execute(
        f"""
        SELECT
            season,
            week,
            game_id,
            game_date,
            play_id,
            home_team,
            away_team,
            posteam,
            defteam,
            roof,
            temp,
            wind,
            weather,
            spread_line,
            total_line,
            qtr,
            time,
            half_seconds_remaining,
            game_seconds_remaining,
            posteam_score,
            defteam_score,
            score_differential,
            posteam_timeouts_remaining,
            defteam_timeouts_remaining,
            down,
            ydstogo,
            yardline_100,
            play_type,
            kick_distance,
            return_yards,
            touchback,
            punt_blocked,
            field_goal_result,
            kicker_player_id,
            kicker_player_name,
            first_down,
            yards_gained,
            timeout,
            timeout_team,
            ep,
            epa,
            wp,
            vegas_wp,
            wpa,
            vegas_wpa,
            "desc" AS play_desc
        FROM read_parquet({files_sql}, union_by_name=true)
        WHERE (down = 4 AND play_type IN ('punt', 'field_goal', 'pass', 'run'))
           OR (timeout = 1 AND qtr IN (3, 4))
        ORDER BY season, week, game_id, play_id
        """
    ).df()

    fd_parsed = fourth_downs["weather"].apply(parse_weather_string).apply(pd.Series)
    fourth_downs = pd.concat([fourth_downs, fd_parsed], axis=1)
    fourth_downs["is_outdoor"] = (~fourth_downs["roof"].isin(["dome", "closed"])).astype(int)
    fourth_downs["temp_nfl_clean"] = fourth_downs["temp"].combine_first(
        fourth_downs["parsed_temp_f"]
    )
    fourth_downs["wind_nfl_clean"] = fourth_downs["wind"].combine_first(
        fourth_downs["parsed_wind_mph"]
    )

    kicks_path = PROCESSED_DIR / "kicks.parquet"
    fd_path = PROCESSED_DIR / "fourth_downs.parquet"
    kicks.to_parquet(kicks_path, index=False)
    fourth_downs.to_parquet(fd_path, index=False)

    missing_before = int(((kicks["is_outdoor"] == 1) & (kicks["temp"].isna())).sum())
    missing_after = int(((kicks["is_outdoor"] == 1) & (kicks["temp_nfl_clean"].isna())).sum())
    print(
        f"Saved {len(kicks):,} kicks -> {kicks_path.name} "
        f"(outdoor missing temp reduced {missing_before} -> {missing_after})"
    )
    print(f"Saved {len(fourth_downs):,} 4th-down/timeout rows -> {fd_path.name}")
    return kicks_path, fd_path
