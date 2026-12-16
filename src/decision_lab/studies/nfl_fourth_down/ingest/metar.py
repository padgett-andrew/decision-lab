"""Historical hourly ASOS/METAR enrichment and stadium wind-vector atmospheric physics."""

from __future__ import annotations

import io
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from decision_lab.studies.nfl_fourth_down.config import (
    END_SEASON,
    IEM_ASOS_URL,
    METAR_DIR,
    PROCESSED_DIR,
    START_SEASON,
    ensure_dirs,
)
from decision_lab.studies.nfl_fourth_down.ingest.nflverse import load_stadiums

# Physical constants for moist-air density calculation
R_DRY = 287.058  # J / (kg * K)
R_VAPOR = 461.495  # J / (kg * K)
STANDARD_DOME_AIR_DENSITY = 1.199  # kg/m^3 at 70°F, 45% RH, sea level (29.92 inHg)


def compute_air_density_kg_m3(
    temp_f: float,
    dewpoint_f: float | None = None,
    altimeter_inhg: float | None = None,
    elevation_ft: float = 500.0,
) -> float:
    """Compute moist air density (kg/m^3) from temperature, dew point, altimeter, and elevation.

    Uses the barometric formula to convert sea-level altimeter setting to local station pressure,
    then Magnus-Tetens saturation vapor pressure for moisture correction.
    """
    temp_c = (temp_f - 32.0) * 5.0 / 9.0
    temp_k = temp_c + 273.15

    # Sea-level pressure in Pa (default 29.92 inHg = 101325 Pa)
    slp_pa = (altimeter_inhg if altimeter_inhg and altimeter_inhg > 25 else 29.92) * 3386.389
    elev_m = max(0.0, elevation_ft) * 0.3048

    # Station pressure adjusted for stadium elevation
    p_station_pa = slp_pa * (1.0 - 2.25577e-5 * elev_m) ** 5.25588

    # Vapor pressure from dew point (default ~50% RH if missing)
    if dewpoint_f is not None and not np.isnan(dewpoint_f):
        td_c = min(temp_c, (dewpoint_f - 32.0) * 5.0 / 9.0)
        p_vapor_pa = 610.94 * math.exp((17.625 * td_c) / (td_c + 243.04))
    else:
        e_sat_pa = 610.94 * math.exp((17.625 * temp_c) / (temp_c + 243.04))
        p_vapor_pa = 0.50 * e_sat_pa

    p_dry_pa = max(1000.0, p_station_pa - p_vapor_pa)
    rho = (p_dry_pa / (R_DRY * temp_k)) + (p_vapor_pa / (R_VAPOR * temp_k))
    return float(rho)


def decompose_wind_vectors(
    wind_mph: float,
    wind_dir_deg: float | None,
    stadium_azimuth_deg: float,
) -> tuple[float, float]:
    """Decompose wind speed into (crosswind_mph, axial_wind_mph) relative to stadium field axis.

    `stadium_azimuth_deg` is the compass heading (0..180) of the field's endzone-to-endzone axis.
    When wind direction is unknown, returns isotropic RMS expectation (w * sqrt(0.5), w * sqrt(0.5)).
    """
    if wind_mph is None or np.isnan(wind_mph) or wind_mph <= 0:
        return (0.0, 0.0)
    if wind_dir_deg is None or np.isnan(wind_dir_deg):
        iso = float(wind_mph) * math.sqrt(0.5)
        return (iso, iso)

    delta_rad = math.radians(wind_dir_deg - stadium_azimuth_deg)
    crosswind = abs(float(wind_mph) * math.sin(delta_rad))
    axial = abs(float(wind_mph) * math.cos(delta_rad))
    return (crosswind, axial)


def fetch_station_metar(
    station: str,
    start_year: int = START_SEASON,
    end_year: int = END_SEASON + 1,
    force: bool = False,
) -> Path | None:
    """Download hourly ASOS/METAR observations from Iowa Environmental Mesonet and cache as parquet."""
    ensure_dirs()
    dest = METAR_DIR / f"asos_{station}_{start_year}_{end_year}.parquet"
    if dest.exists() and dest.stat().st_size > 10_000 and not force:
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
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "decision-lab/0.2 (research; apadgett.com)"}
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read().decode("utf-8", errors="ignore")
            df = pd.read_csv(io.StringIO(raw), low_memory=False)
            if df.empty or "valid" not in df.columns:
                return None
            df["valid_utc"] = pd.to_datetime(df["valid"], utc=True, errors="coerce")
            df = df.dropna(subset=["valid_utc"])
            # Filter to NFL season months (Sep-Feb) to keep parquet compact
            df = df[df["valid_utc"].dt.month.isin([9, 10, 11, 12, 1, 2])].copy()
            for col in ["tmpf", "dwpf", "relh", "drct", "sknt", "alti", "gust", "p01i"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            df["wind_mph"] = df["sknt"] * 1.15078
            df["gust_mph"] = df["gust"] * 1.15078
            keep = [
                "station",
                "valid_utc",
                "tmpf",
                "dwpf",
                "relh",
                "drct",
                "wind_mph",
                "gust_mph",
                "alti",
                "p01i",
            ]
            df = df[[c for c in keep if c in df.columns]].sort_values("valid_utc")
            df.to_parquet(dest, index=False)
            return dest
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503) and attempt < 3:
                wait = 2.0 * (2**attempt)
                time.sleep(wait)
                continue
            print(f"Warning: failed to fetch METAR for {station}: {exc}")
            return None
        except Exception as exc:
            print(f"Warning: failed to fetch METAR for {station}: {exc}")
            return None
    return None


def _estimate_play_utc(row: pd.Series) -> pd.Timestamp:
    """Estimate exact UTC timestamp of a play using nflverse `time_of_day`, `start_time`, or game_date."""
    # 1. Best source: nflverse `time_of_day` (ISO UTC timestamp on recent seasons, e.g., 2026!)
    tod = row.get("time_of_day")
    if isinstance(tod, str) and len(tod) >= 16 and "T" in tod:
        ts = pd.to_datetime(tod, utc=True, errors="coerce")
        if pd.notna(ts):
            return ts

    # 2. Fallback: game_date + start_time (ET) + elapsed game clock offset (~12 min real per 5 min game clock)
    game_date = str(row["game_date"])
    st = row.get("start_time")
    tz = "America/New_York"  # nflverse start_time is reported in Eastern Time
    hour, minute = 13, 0
    if isinstance(st, str) and ":" in st:
        parts = st.split(":")
        try:
            hour = int(parts[0])
            minute = int(parts[1])
            if hour < 10:  # Handle 12-hour format edge cases (e.g., 1:00 -> 13:00)
                hour += 12
        except ValueError:
            pass

    base_local = pd.Timestamp(f"{game_date} {hour:02d}:{minute:02d}:00", tz=tz)
    gsr = row.get("game_seconds_remaining")
    elapsed_game_min = (3600.0 - float(gsr)) / 60.0 if pd.notna(gsr) else 30.0
    # ~3.0 real minutes per 1 game minute + 15 min halftime if in 2nd half
    real_offset_min = elapsed_game_min * 2.8 + (15.0 if elapsed_game_min > 30 else 0.0)
    return (base_local + pd.Timedelta(minutes=real_offset_min)).tz_convert("UTC")


def enrich_kicks_with_metar(force_fetch: bool = False) -> Path:
    """Enrich processed kicks with nearest hourly IEM ASOS/METAR obs and atmospheric physics."""
    ensure_dirs()
    kicks_path = PROCESSED_DIR / "kicks.parquet"
    if not kicks_path.exists():
        raise FileNotFoundError(f"{kicks_path} not found. Run `decision-lab nfl ingest` first.")

    kicks = pd.read_parquet(kicks_path)
    stadiums = load_stadiums()

    outdoor_stations = sorted(
        {
            info["station"]
            for info in stadiums.values()
            if info.get("roof") == "outdoors" and info.get("station")
        }
    )
    print(
        f"Fetching/loading IEM ASOS/METAR archives sequentially for {len(outdoor_stations)} outdoor stations..."
    )
    station_paths: dict[str, Path | None] = {}
    for st in outdoor_stations:
        dest = METAR_DIR / f"asos_{st}_{START_SEASON}_{END_SEASON + 1}.parquet"
        already_cached = dest.exists() and dest.stat().st_size > 10_000 and not force_fetch
        station_paths[st] = fetch_station_metar(st, force=force_fetch)
        if not already_cached:
            time.sleep(0.6)

    metar_frames: dict[str, pd.DataFrame] = {}
    for st, path in station_paths.items():
        if path and path.exists():
            df = pd.read_parquet(path)
            if not df.empty:
                metar_frames[st] = df.sort_values("valid_utc").reset_index(drop=True)

    kicks["play_utc"] = kicks.apply(_estimate_play_utc, axis=1)

    # Merge nearest METAR observation within +-90 minutes for each outdoor station
    metar_cols = [
        "metar_tmpf",
        "metar_dwpf",
        "metar_relh",
        "metar_drct",
        "metar_wind_mph",
        "metar_gust_mph",
        "metar_alti",
        "metar_p01i",
        "metar_matched",
    ]
    for col in metar_cols:
        kicks[col] = np.nan
    kicks["metar_matched"] = 0

    for st, mdf in metar_frames.items():
        mask = (kicks["is_outdoor"] == 1) & (kicks["metar_station"] == st)
        if not mask.any():
            continue
        sub = kicks.loc[mask, ["play_utc"]].copy()
        sub["_orig_idx"] = sub.index
        sub = sub.sort_values("play_utc")
        # Ensure matching datetime precision (ns, UTC)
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
        kicks.loc[matched_idx, "metar_tmpf"] = merged.loc[matched_idx, "tmpf"]
        kicks.loc[matched_idx, "metar_dwpf"] = merged.loc[matched_idx, "dwpf"]
        kicks.loc[matched_idx, "metar_relh"] = merged.loc[matched_idx, "relh"]
        kicks.loc[matched_idx, "metar_drct"] = merged.loc[matched_idx, "drct"]
        kicks.loc[matched_idx, "metar_wind_mph"] = merged.loc[matched_idx, "wind_mph"]
        kicks.loc[matched_idx, "metar_gust_mph"] = merged.loc[matched_idx, "gust_mph"]
        kicks.loc[matched_idx, "metar_alti"] = merged.loc[matched_idx, "alti"]
        kicks.loc[matched_idx, "metar_p01i"] = merged.loc[matched_idx, "p01i"]
        kicks.loc[matched_idx, "metar_matched"] = 1

    # Construct best-available effective physics variables
    # Outdoor: prefer METAR where available, fallback to cleaned nflverse temp/wind
    # Indoor/closed: controlled 70°F, 0 mph wind, local stadium elevation pressure
    eff_temp = np.where(
        kicks["is_outdoor"] == 0,
        70.0,
        kicks["metar_tmpf"].combine_first(kicks["temp_nfl_clean"]).fillna(58.0),
    )
    eff_wind = np.where(
        kicks["is_outdoor"] == 0,
        0.0,
        kicks["metar_wind_mph"].combine_first(kicks["wind_nfl_clean"]).fillna(6.0),
    )
    eff_wind_dir = np.where(
        kicks["is_outdoor"] == 0,
        np.nan,
        kicks["metar_drct"].combine_first(kicks["parsed_wind_dir_deg"]),
    )
    eff_dwpf = np.where(kicks["is_outdoor"] == 0, 48.0, kicks["metar_dwpf"])
    eff_alti = np.where(kicks["is_outdoor"] == 0, 29.92, kicks["metar_alti"].fillna(29.92))

    kicks["eff_temp_f"] = eff_temp
    kicks["eff_wind_mph"] = eff_wind
    kicks["eff_wind_dir_deg"] = eff_wind_dir
    kicks["eff_gust_mph"] = np.where(
        kicks["is_outdoor"] == 0,
        0.0,
        np.where(kicks["metar_gust_mph"].notna(), kicks["metar_gust_mph"], eff_wind),
    )
    kicks["has_precip"] = np.where(
        kicks["is_outdoor"] == 0, 0, (kicks["metar_p01i"].fillna(0.0) > 0.0).astype(int)
    )

    # Compute air density and stadium-aligned wind vectors
    air_densities = []
    crosswinds = []
    axial_winds = []
    for t_f, td_f, alti, elev, w_mph, w_dir, az, out in zip(
        kicks["eff_temp_f"],
        eff_dwpf,
        eff_alti,
        kicks["elevation_ft"],
        kicks["eff_wind_mph"],
        kicks["eff_wind_dir_deg"],
        kicks["azimuth_deg"],
        kicks["is_outdoor"],
    ):
        rho = compute_air_density_kg_m3(
            float(t_f),
            None if pd.isna(td_f) else float(td_f),
            None if pd.isna(alti) else float(alti),
            float(elev),
        )
        air_densities.append(rho)
        if out == 0:
            crosswinds.append(0.0)
            axial_winds.append(0.0)
        else:
            cw, aw = decompose_wind_vectors(
                float(w_mph), None if pd.isna(w_dir) else float(w_dir), float(az)
            )
            crosswinds.append(cw)
            axial_winds.append(aw)

    kicks["air_density_kg_m3"] = air_densities
    kicks["air_density_pct_vs_dome"] = (
        (kicks["air_density_kg_m3"] - STANDARD_DOME_AIR_DENSITY) / STANDARD_DOME_AIR_DENSITY
    ) * 100.0
    kicks["crosswind_mph"] = crosswinds
    kicks["axial_wind_mph"] = axial_winds

    out_path = PROCESSED_DIR / "kicks_enriched.parquet"
    kicks.to_parquet(out_path, index=False)

    outdoor_n = int((kicks["is_outdoor"] == 1).sum())
    matched_n = int(((kicks["is_outdoor"] == 1) & (kicks["metar_matched"] == 1)).sum())
    print(
        f"Enriched {len(kicks):,} kicks -> {out_path.name} "
        f"(METAR matched {matched_n:,}/{outdoor_n:,} outdoor kicks = {100*matched_n/max(1,outdoor_n):.1f}%)"
    )
    return out_path
