"""Download and normalize nflverse play-by-play data (2016–2026)."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from decision_lab.studies.nfl_fourth_down.config import (
    END_SEASON,
    NFLVERSE_DIR,
    NFLVERSE_PBP_URL,
    PROCESSED_DIR,
    STADIUMS_PATH,
    START_SEASON,
)
from decision_lab.studies.nfl_fourth_down.ingest.io_utils import (
    atomic_write_bytes,
    atomic_write_parquet,
    fetch_https_bytes,
)

MIN_PBP_CACHE_BYTES = 1_000_000
END_OF_HALF_SECONDS = 25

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

# Known international/neutral venues keyed by nflverse `stadium_id`.
# Station is left as None so international games are never erroneously matched to US airports.
NEUTRAL_STADIUMS: dict[str, dict[str, Any]] = {
    "LON00": {
        "stadium": "Wembley Stadium",
        "station": None,
        "elevation_ft": 100.0,
        "azimuth_deg": 90.0,
        "tz": "Europe/London",
    },
    "LON01": {
        "stadium": "Twickenham Stadium",
        "station": None,
        "elevation_ft": 40.0,
        "azimuth_deg": 0.0,
        "tz": "Europe/London",
    },
    "LON02": {
        "stadium": "Tottenham Hotspur Stadium",
        "station": None,
        "elevation_ft": 60.0,
        "azimuth_deg": 0.0,
        "tz": "Europe/London",
    },
    "MEX00": {
        "stadium": "Estadio Azteca",
        "station": None,
        "elevation_ft": 7200.0,
        "azimuth_deg": 18.0,
        "tz": "America/Mexico_City",
    },
    "GER00": {
        "stadium": "Allianz Arena",
        "station": None,
        "elevation_ft": 1690.0,
        "azimuth_deg": 0.0,
        "tz": "Europe/Berlin",
    },
    "GER01": {
        "stadium": "Deutsche Bank Park",
        "station": None,
        "elevation_ft": 364.0,
        "azimuth_deg": 15.0,
        "tz": "Europe/Berlin",
    },
    "BRA00": {
        "stadium": "Arena Corinthians",
        "station": None,
        "elevation_ft": 2460.0,
        "azimuth_deg": 0.0,
        "tz": "America/Sao_Paulo",
    },
    "SAO00": {
        "stadium": "Arena Corinthians",
        "station": None,
        "elevation_ft": 2460.0,
        "azimuth_deg": 0.0,
        "tz": "America/Sao_Paulo",
    },
    "MAD00": {
        "stadium": "Santiago Bernabéu",
        "station": None,
        "elevation_ft": 2150.0,
        "azimuth_deg": 0.0,
        "tz": "Europe/Madrid",
    },
    "DUB00": {
        "stadium": "Croke Park",
        "station": None,
        "elevation_ft": 80.0,
        "azimuth_deg": 0.0,
        "tz": "Europe/Dublin",
    },
}

_KICKS_SQL = """
SELECT
    season,
    week,
    game_id,
    game_date,
    start_time,
    time_of_day,
    play_id,
    location,
    stadium_id,
    stadium,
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
FROM read_parquet($1, union_by_name=true)
WHERE play_type = 'field_goal'
  AND field_goal_result IN ('made', 'missed', 'blocked')
  AND kick_distance IS NOT NULL
ORDER BY season, week, game_id, play_id
"""

_FOURTH_DOWNS_SQL = """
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
FROM read_parquet($1, union_by_name=true)
WHERE (down = 4 AND play_type IN ('punt', 'field_goal', 'pass', 'run'))
   OR (timeout = 1 AND qtr IN (3, 4))
ORDER BY season, week, game_id, play_id
"""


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

    wind_m = re.search(r"Wind:\s*(?:([NSEW]{1,3})\s+)?(\d+(?:\.\d+)?)\s*mph", weather, re.IGNORECASE)
    if wind_m:
        compass = wind_m.group(1)
        if compass and compass.upper() in COMPASS_TO_DEG:
            result["parsed_wind_dir_deg"] = COMPASS_TO_DEG[compass.upper()]
        result["parsed_wind_mph"] = float(wind_m.group(2))
    elif re.search(r"Wind:\s*calm", weather, re.IGNORECASE):
        result["parsed_wind_mph"] = 0.0

    return result


def _download_https_file(url: str, dest: Path) -> None:
    data = fetch_https_bytes(url, timeout=120)
    atomic_write_bytes(data, dest)


def download_season(
    season: int,
    force: bool = False,
    *,
    nflverse_dir: Path | None = None,
) -> Path:
    base_dir = NFLVERSE_DIR if nflverse_dir is None else nflverse_dir
    base_dir.mkdir(parents=True, exist_ok=True)
    dest = base_dir / f"play_by_play_{season}.parquet"
    if dest.exists() and dest.stat().st_size > MIN_PBP_CACHE_BYTES and not force:
        return dest
    url = NFLVERSE_PBP_URL.format(season=season)
    _download_https_file(url, dest)
    return dest


def download_all_seasons(
    start_season: int = START_SEASON,
    end_season: int = END_SEASON,
    force: bool = False,
    *,
    nflverse_dir: Path | None = None,
) -> list[Path]:
    seasons = list(range(start_season, end_season + 1))
    with ThreadPoolExecutor(max_workers=6) as executor:
        return list(executor.map(lambda s: download_season(s, force=force, nflverse_dir=nflverse_dir), seasons))


def load_stadiums(path: Path | None = None) -> dict[str, dict[str, Any]]:
    target = STADIUMS_PATH if path is None else path
    with target.open("r", encoding="utf-8") as f:
        loaded: dict[str, dict[str, Any]] = json.load(f)
    return loaded


def _resolve_stadium_metadata(
    row: pd.Series,
    stadiums: dict[str, dict[str, Any]],
) -> tuple[str, str | None, float, float, str]:
    """Resolve stadium metadata without mapping international/neutral sites to US home airports."""
    loc = str(row.get("location", "") or "").strip().lower()
    stad_id = str(row.get("stadium_id", "") or "").strip().upper()
    home_team = str(row.get("home_team", "") or "")

    if loc == "neutral" or stad_id in NEUTRAL_STADIUMS:
        neutral = NEUTRAL_STADIUMS.get(stad_id)
        if neutral is not None:
            return (
                str(neutral["stadium"]),
                None,
                float(neutral["elevation_ft"]),
                float(neutral["azimuth_deg"]),
                str(neutral["tz"]),
            )
        raw_stad = row.get("stadium")
        stad_name = str(raw_stad) if pd.notna(raw_stad) and str(raw_stad).strip() else f"Neutral ({home_team})"
        return (stad_name, None, 500.0, 0.0, "America/New_York")

    info = stadiums.get(home_team, {})
    station_val = info.get("station")
    return (
        str(info.get("stadium", home_team)),
        str(station_val) if station_val is not None else None,
        float(info.get("elevation_ft", 500.0)),
        float(info.get("azimuth_deg", 0.0)),
        str(info.get("tz", "America/New_York")),
    )


def build_base_tables(
    start_season: int = START_SEASON,
    end_season: int = END_SEASON,
    *,
    nflverse_dir: Path | None = None,
    processed_dir: Path | None = None,
    skip_download: bool = False,
) -> tuple[Path, Path]:
    """Extract normalized kicks and 4th-down tables from cached nflverse parquet files."""
    raw_dir = NFLVERSE_DIR if nflverse_dir is None else nflverse_dir
    out_dir = PROCESSED_DIR if processed_dir is None else processed_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not skip_download:
        download_all_seasons(start_season, end_season, nflverse_dir=raw_dir)
    stadiums = load_stadiums()

    parquet_files = [str(raw_dir / f"play_by_play_{s}.parquet") for s in range(start_season, end_season + 1)]

    con = duckdb.connect()
    try:
        kicks = con.execute(_KICKS_SQL, [parquet_files]).df()
        fourth_downs = con.execute(_FOURTH_DOWNS_SQL, [parquet_files]).df()
    finally:
        con.close()

    parsed = kicks["weather"].apply(parse_weather_string).apply(pd.Series)
    kicks = pd.concat([kicks, parsed], axis=1)
    kicks["is_outdoor"] = (~kicks["roof"].isin(["dome", "closed"])).astype(int)
    kicks["temp_nfl_clean"] = kicks["temp"].combine_first(kicks["parsed_temp_f"])
    kicks["wind_nfl_clean"] = kicks["wind"].combine_first(kicks["parsed_wind_mph"])
    kicks["is_end_of_half"] = (kicks["half_seconds_remaining"].fillna(999) <= END_OF_HALF_SECONDS).astype(int)

    meta_rows = [_resolve_stadium_metadata(row, stadiums) for _, row in kicks.iterrows()]
    kicks["stadium_name"] = [m[0] for m in meta_rows]
    kicks["metar_station"] = [m[1] for m in meta_rows]
    kicks["elevation_ft"] = [m[2] for m in meta_rows]
    kicks["azimuth_deg"] = [m[3] for m in meta_rows]
    kicks["stadium_tz"] = [m[4] for m in meta_rows]

    fd_parsed = fourth_downs["weather"].apply(parse_weather_string).apply(pd.Series)
    fourth_downs = pd.concat([fourth_downs, fd_parsed], axis=1)
    fourth_downs["is_outdoor"] = (~fourth_downs["roof"].isin(["dome", "closed"])).astype(int)
    fourth_downs["temp_nfl_clean"] = fourth_downs["temp"].combine_first(fourth_downs["parsed_temp_f"])
    fourth_downs["wind_nfl_clean"] = fourth_downs["wind"].combine_first(fourth_downs["parsed_wind_mph"])

    kicks_path = atomic_write_parquet(kicks, out_dir / "kicks.parquet")
    fd_path = atomic_write_parquet(fourth_downs, out_dir / "fourth_downs.parquet")

    missing_before = int(((kicks["is_outdoor"] == 1) & (kicks["temp"].isna())).sum())
    missing_after = int(((kicks["is_outdoor"] == 1) & (kicks["temp_nfl_clean"].isna())).sum())
    print(
        f"Saved {len(kicks):,} kicks -> {kicks_path.name} "
        f"(outdoor missing temp reduced {missing_before} -> {missing_after})"
    )
    print(f"Saved {len(fourth_downs):,} 4th-down/timeout rows -> {fd_path.name}")
    return kicks_path, fd_path
