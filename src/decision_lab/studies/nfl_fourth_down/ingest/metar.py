"""Historical hourly ASOS/METAR enrichment for NFL kicking weather data."""

from __future__ import annotations

import io
import time
import urllib.parse
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from decision_lab.studies.nfl_fourth_down.config import (
    END_SEASON,
    IEM_ASOS_URL,
    METAR_DIR,
    PROCESSED_DIR,
    START_SEASON,
)
from decision_lab.studies.nfl_fourth_down.ingest.io_utils import (
    atomic_write_parquet,
    fetch_https_text,
)
from decision_lab.studies.nfl_fourth_down.models.physics import (
    STANDARD_DOME_AIR_DENSITY,
    compute_air_density_kg_m3,
    decompose_wind_vectors,
)

MIN_METAR_CACHE_BYTES = 10_000
MIN_ISO_TIMESTAMP_LEN = 16
# NFL kickoffs span 09:00 AM (Europe morning games) through 08:30 PM (prime time):
# bare 12-hour strings with hour in 1..8 are afternoon/evening (+12), while 9:xx stays 09:xx AM.
TWELVE_HOUR_CUTOFF = 9
NOON_HOUR = 12
FIRST_HALF_GAME_MIN = 30
KNOTS_TO_MPH = 1.15078

_METAR_VALUE_COLS = ("tmpf", "dwpf", "relh", "drct", "wind_mph", "gust_mph", "alti", "p01i")
_METAR_JOIN_COLS = (
    ("tmpf", "metar_tmpf"),
    ("dwpf", "metar_dwpf"),
    ("relh", "metar_relh"),
    ("drct", "metar_drct"),
    ("wind_mph", "metar_wind_mph"),
    ("gust_mph", "metar_gust_mph"),
    ("alti", "metar_alti"),
    ("p01i", "metar_p01i"),
)


def _parse_iem_metar_csv(raw_csv: str) -> pd.DataFrame | None:
    df = pd.read_csv(io.StringIO(raw_csv), low_memory=False)
    if df.empty or "valid" not in df.columns:
        return None
    df["valid_utc"] = pd.to_datetime(df["valid"], utc=True, errors="coerce")
    df = df.dropna(subset=["valid_utc"])
    df = df[df["valid_utc"].dt.month.isin([9, 10, 11, 12, 1, 2])].copy()
    for col in ("tmpf", "dwpf", "relh", "drct", "sknt", "alti", "gust", "p01i"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["wind_mph"] = df["sknt"] * KNOTS_TO_MPH if "sknt" in df.columns else np.nan
    df["gust_mph"] = df["gust"] * KNOTS_TO_MPH if "gust" in df.columns else np.nan
    keep = ["station", "valid_utc", *_METAR_VALUE_COLS]
    return df[[c for c in keep if c in df.columns]].sort_values("valid_utc")


def fetch_station_metar(
    station: str,
    start_year: int = START_SEASON,
    end_year: int = END_SEASON + 1,
    force: bool = False,
    *,
    metar_dir: Path | None = None,
) -> Path | None:
    """Download hourly ASOS/METAR observations from Iowa Environmental Mesonet and cache atomically."""
    base_dir = METAR_DIR if metar_dir is None else metar_dir
    base_dir.mkdir(parents=True, exist_ok=True)
    dest = base_dir / f"asos_{station}_{start_year}_{end_year}.parquet"
    if dest.exists() and dest.stat().st_size > MIN_METAR_CACHE_BYTES and not force:
        return dest

    params = {
        "station": station,
        "data": ["tmpf", "dwpf", "relh", "drct", "sknt", "alti", "gust", "p01i"],
        "year1": str(start_year),
        "month1": "9",
        "day1": "1",
        "year2": str(end_year),
        "month2": "2",
        "day2": "28",
        "tz": "Etc/UTC",
        "format": "onlycomma",
        "latlon": "no",
        "elev": "no",
        "missing": "empty",
        "trace": "0.0001",
        "direct": "no",
        "report_type": ["3", "4"],
    }
    url = f"{IEM_ASOS_URL}?{urllib.parse.urlencode(params, doseq=True)}"
    try:
        parsed_df = _parse_iem_metar_csv(fetch_https_text(url, timeout=60))
        if parsed_df is None:
            return None
        return atomic_write_parquet(parsed_df, dest)
    except Exception as exc:
        print(f"Warning: failed to fetch METAR for {station}: {exc}")
        return None


def _parse_kickoff_hm(start_time: object) -> tuple[int, int]:
    """Parse nflverse kickoff time string into 24-hour (hour, minute) preserving 9:30 AM games."""
    hour, minute = 13, 0
    if not isinstance(start_time, str) or ":" not in start_time:
        return hour, minute
    cleaned = start_time.split(",")[-1].strip()
    upper = cleaned.upper()
    is_am = "AM" in upper
    is_pm = "PM" in upper
    time_part = upper.replace("AM", "").replace("PM", "").strip()
    parts = time_part.split(":")
    try:
        parsed_hour = int(parts[0])
        parsed_min = int(parts[1])
    except (ValueError, IndexError):
        return hour, minute

    if is_am:
        parsed_hour = 0 if parsed_hour == NOON_HOUR else parsed_hour
    elif is_pm:
        parsed_hour = parsed_hour if parsed_hour == NOON_HOUR else parsed_hour + NOON_HOUR
    elif 1 <= parsed_hour < TWELVE_HOUR_CUTOFF:
        parsed_hour += NOON_HOUR
    return parsed_hour, parsed_min


def _estimate_play_utc(row: pd.Series) -> pd.Timestamp:
    """Estimate exact UTC timestamp of a play using `time_of_day`, or `start_time` + `stadium_tz`."""
    tod = row.get("time_of_day")
    if isinstance(tod, str) and len(tod) >= MIN_ISO_TIMESTAMP_LEN and "T" in tod:
        ts = pd.to_datetime(tod, utc=True, errors="coerce")
        if pd.notna(ts):
            return ts

    game_date = str(row["game_date"])
    raw_tz = row.get("stadium_tz")
    tz = str(raw_tz).strip() if isinstance(raw_tz, str) and str(raw_tz).strip() else "America/New_York"
    hour, minute = _parse_kickoff_hm(row.get("start_time"))

    naive_local = pd.Timestamp(f"{game_date} {hour:02d}:{minute:02d}:00")
    try:
        base_local = naive_local.tz_localize(tz, ambiguous=True, nonexistent="shift_forward")
    except Exception:
        base_local = naive_local.tz_localize("America/New_York", ambiguous=True, nonexistent="shift_forward")

    gsr = row.get("game_seconds_remaining")
    elapsed_game_min = (3600.0 - float(gsr)) / 60.0 if pd.notna(gsr) else 30.0
    real_offset_min = elapsed_game_min * 2.8 + (15.0 if elapsed_game_min > FIRST_HALF_GAME_MIN else 0.0)
    return (base_local + pd.Timedelta(minutes=real_offset_min)).tz_convert("UTC")


def _load_outdoor_metar_frames(
    stations: Iterable[str],
    *,
    force_fetch: bool,
    metar_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Load/fetch hourly METAR archives for every station with at least one outdoor kick."""
    base_dir = METAR_DIR if metar_dir is None else metar_dir
    unique_stations = sorted({str(st).strip() for st in stations if st is not None and str(st).strip()})
    print(f"Fetching/loading IEM ASOS/METAR archives sequentially for {len(unique_stations)} stations...")
    metar_frames: dict[str, pd.DataFrame] = {}
    for st in unique_stations:
        dest = base_dir / f"asos_{st}_{START_SEASON}_{END_SEASON + 1}.parquet"
        already_cached = dest.exists() and dest.stat().st_size > MIN_METAR_CACHE_BYTES and not force_fetch
        path = fetch_station_metar(st, force=force_fetch, metar_dir=base_dir)
        if not already_cached:
            time.sleep(0.6)
        if path and path.exists():
            df = pd.read_parquet(path)
            if not df.empty:
                metar_frames[st] = df.sort_values("valid_utc").reset_index(drop=True)
    return metar_frames


def _merge_station_metar(kicks: pd.DataFrame, metar_frames: dict[str, pd.DataFrame]) -> None:
    """Attach nearest hourly METAR observation within +-90 minutes per outdoor station in place."""
    for _, dest_col in _METAR_JOIN_COLS:
        kicks[dest_col] = np.nan
    kicks["metar_matched"] = 0

    for st, mdf in metar_frames.items():
        mask = (kicks["is_outdoor"] == 1) & (kicks["metar_station"] == st)
        if not mask.any():
            continue
        sub = kicks.loc[mask, ["play_utc"]].copy()
        sub["_orig_idx"] = sub.index
        sub = sub.sort_values("play_utc")
        sub["play_utc"] = sub["play_utc"].astype("datetime64[ns, UTC]")
        mdf_join = mdf.copy()
        mdf_join["valid_utc"] = mdf_join["valid_utc"].astype("datetime64[ns, UTC]")

        merged = pd.merge_asof(
            sub,
            mdf_join,
            left_on="play_utc",
            right_on="valid_utc",
            direction="nearest",
            tolerance=pd.Timedelta(minutes=90),
        ).set_index("_orig_idx")

        matched_idx = merged.index[merged["valid_utc"].notna()]
        for src_col, dest_col in _METAR_JOIN_COLS:
            if src_col in merged.columns:
                kicks.loc[matched_idx, dest_col] = merged.loc[matched_idx, src_col]
        kicks.loc[matched_idx, "metar_matched"] = 1


def _attach_effective_weather_and_physics(kicks: pd.DataFrame) -> None:
    """Construct effective indoor/outdoor weather variables, air density, and stadium wind vectors."""
    is_indoor = kicks["is_outdoor"] == 0
    eff_temp = np.where(is_indoor, 70.0, kicks["metar_tmpf"].combine_first(kicks["temp_nfl_clean"]).fillna(58.0))
    eff_wind = np.where(is_indoor, 0.0, kicks["metar_wind_mph"].combine_first(kicks["wind_nfl_clean"]).fillna(6.0))
    eff_wind_dir = np.where(is_indoor, np.nan, kicks["metar_drct"].combine_first(kicks["parsed_wind_dir_deg"]))
    eff_dwpf = np.where(is_indoor, 48.0, kicks["metar_dwpf"])
    eff_alti = np.where(is_indoor, 29.92, kicks["metar_alti"].fillna(29.92))

    kicks["eff_temp_f"] = eff_temp
    kicks["eff_wind_mph"] = eff_wind
    kicks["eff_wind_dir_deg"] = eff_wind_dir
    kicks["has_precip"] = np.where(is_indoor, 0, (kicks["metar_p01i"].fillna(0.0) > 0.0).astype(int))

    air_densities: list[float] = []
    crosswinds: list[float] = []
    axial_winds: list[float] = []
    rows = zip(
        kicks["eff_temp_f"],
        eff_dwpf,
        eff_alti,
        kicks["elevation_ft"],
        kicks["eff_wind_mph"],
        kicks["eff_wind_dir_deg"],
        kicks["azimuth_deg"],
        kicks["is_outdoor"],
        strict=True,
    )
    for t_f, td_f, alti, elev, w_mph, w_dir, az, out in rows:
        air_densities.append(
            compute_air_density_kg_m3(
                float(t_f),
                None if pd.isna(td_f) else float(td_f),
                None if pd.isna(alti) else float(alti),
                float(elev),
            )
        )
        cw, aw = (
            (0.0, 0.0)
            if out == 0
            else decompose_wind_vectors(float(w_mph), None if pd.isna(w_dir) else float(w_dir), float(az))
        )
        crosswinds.append(cw)
        axial_winds.append(aw)

    kicks["air_density_kg_m3"] = air_densities
    kicks["air_density_pct_vs_dome"] = (
        (kicks["air_density_kg_m3"] - STANDARD_DOME_AIR_DENSITY) / STANDARD_DOME_AIR_DENSITY
    ) * 100.0
    kicks["crosswind_mph"] = crosswinds
    kicks["axial_wind_mph"] = axial_winds


def enrich_kicks_with_metar(
    force_fetch: bool = False,
    *,
    processed_dir: Path | None = None,
    metar_dir: Path | None = None,
) -> Path:
    """Enrich processed kicks with nearest hourly IEM ASOS/METAR obs and atmospheric physics."""
    out_dir = PROCESSED_DIR if processed_dir is None else processed_dir
    cache_dir = METAR_DIR if metar_dir is None else metar_dir
    kicks_path = out_dir / "kicks.parquet"
    if not kicks_path.exists():
        raise FileNotFoundError(f"{kicks_path} not found. Run `decision-lab nfl ingest` first.")

    kicks = pd.read_parquet(kicks_path)
    outdoor_stations = kicks.loc[kicks["is_outdoor"] == 1, "metar_station"].dropna().astype(str).unique().tolist()
    metar_frames = _load_outdoor_metar_frames(outdoor_stations, force_fetch=force_fetch, metar_dir=cache_dir)

    kicks["play_utc"] = kicks.apply(_estimate_play_utc, axis=1)
    _merge_station_metar(kicks, metar_frames)
    _attach_effective_weather_and_physics(kicks)

    out_path = atomic_write_parquet(kicks, out_dir / "kicks_enriched.parquet")

    outdoor_n = int((kicks["is_outdoor"] == 1).sum())
    matched_n = int(((kicks["is_outdoor"] == 1) & (kicks["metar_matched"] == 1)).sum())
    print(
        f"Enriched {len(kicks):,} kicks -> {out_path.name} "
        f"(METAR matched {matched_n:,}/{outdoor_n:,} outdoor kicks = {100 * matched_n / max(1, outdoor_n):.1f}%)"
    )
    return out_path


__all__ = [
    "enrich_kicks_with_metar",
    "fetch_station_metar",
]
