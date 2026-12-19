"""Offline unit tests for NFL ingest modules (io_utils, nflverse, metar, datasets) and stadiums.json."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from decision_lab.studies.nfl_fourth_down.ingest import io_utils, metar, nflverse
from decision_lab.studies.nfl_fourth_down.ingest.datasets import (
    load_enriched_tables,
    load_model_bundle,
    save_model_bundle,
)
from tests.studies.nfl_fourth_down.fixtures import make_synthetic_models


def _make_pbp_fg_row(**overrides: Any) -> dict[str, Any]:
    """Return a baseline synthetic nflverse field-goal PBP row with optional field overrides."""
    base: dict[str, Any] = {
        "season": 2026,
        "week": 5,
        "game_id": "2026_05_BUF_GB",
        "game_date": "2026-10-11",
        "start_time": "13:00:00",
        "time_of_day": "2026-10-11T18:30:00Z",
        "play_id": 100,
        "location": "Home",
        "stadium_id": "GNB00",
        "stadium": "Lambeau Field",
        "home_team": "GB",
        "away_team": "BUF",
        "posteam": "GB",
        "defteam": "BUF",
        "kicker_player_id": "K1",
        "kicker_player_name": "T.Smack",
        "play_type": "field_goal",
        "kick_distance": 52.0,
        "field_goal_result": "made",
        "roof": "outdoors",
        "surface": "grass",
        "temp": 48.0,
        "wind": 9.0,
        "weather": "Clear Temp: 48° F, Wind: NW 9 mph",
        "spread_line": -2.5,
        "total_line": 46.5,
        "qtr": 3,
        "time": "05:00",
        "half_seconds_remaining": 1200.0,
        "game_seconds_remaining": 1200.0,
        "posteam_score": 17,
        "defteam_score": 14,
        "score_differential": 3.0,
        "posteam_timeouts_remaining": 3,
        "defteam_timeouts_remaining": 3,
        "yardline_100": 35.0,
        "down": 4,
        "ydstogo": 7,
        "return_yards": 0.0,
        "touchback": 0,
        "punt_blocked": 0,
        "first_down": 0,
        "yards_gained": 0,
        "timeout": 0,
        "timeout_team": None,
        "ep": 2.0,
        "epa": 1.0,
        "wp": 0.65,
        "vegas_wp": 0.66,
        "wpa": 0.04,
        "vegas_wpa": 0.04,
        "desc": "52 yd FG GOOD",
    }
    base.update(overrides)
    return base


def test_stadiums_json_completeness_and_physical_bounds() -> None:
    stadiums = nflverse.load_stadiums()
    current_32 = {
        "ARI",
        "ATL",
        "BAL",
        "BUF",
        "CAR",
        "CHI",
        "CIN",
        "CLE",
        "DAL",
        "DEN",
        "DET",
        "GB",
        "HOU",
        "IND",
        "JAX",
        "KC",
        "LA",
        "LAC",
        "LV",
        "MIA",
        "MIN",
        "NE",
        "NO",
        "NYG",
        "NYJ",
        "PHI",
        "PIT",
        "SEA",
        "SF",
        "TB",
        "TEN",
        "WAS",
    }
    assert current_32 <= set(stadiums.keys())
    assert {"OAK", "SD"} <= set(stadiums.keys())

    for team, info in stadiums.items():
        assert isinstance(info["stadium"], str) and info["stadium"].strip(), f"Empty stadium for {team}"
        assert isinstance(info["station"], str) and len(info["station"]) == 3, f"Bad station for {team}"
        assert 0.0 <= float(info["elevation_ft"]) <= 6000.0
        assert 0.0 <= float(info["azimuth_deg"]) <= 180.0
        assert info["roof"] in {"outdoors", "dome", "closed"}
        assert ZoneInfo(info["tz"]) is not None


def test_io_utils_https_validation_transient_retries_and_atomic_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for bad_url in ("http://example.com/a", "file:///etc/passwd", "ftp://example.com/a"):
        with pytest.raises(ValueError, match="https://"):
            io_utils.fetch_https_bytes(bad_url)

    attempts = {"n": 0}

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    def _flaky_urlopen(_req: object, timeout: int = 60) -> _FakeResp:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise urllib.error.HTTPError("https://example.com", 503, "Busy", {}, None)  # type: ignore[arg-type]
        return _FakeResp(b"hello-metar")

    monkeypatch.setattr(io_utils.urllib.request, "urlopen", _flaky_urlopen)
    monkeypatch.setattr(io_utils.time, "sleep", lambda _s: None)
    assert io_utils.fetch_https_text("https://example.com/ok", max_attempts=4) == "hello-metar"
    assert attempts["n"] == 3

    dest = tmp_path / "data.bin"
    io_utils.atomic_write_bytes(b"payload", dest)
    assert dest.read_bytes() == b"payload"
    assert not list(tmp_path.glob("*.tmp"))


def test_nflverse_download_cache_and_build_base_tables_neutral_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "proc"
    raw_dir.mkdir()

    downloaded_urls: list[str] = []
    monkeypatch.setattr(
        nflverse,
        "_download_https_file",
        lambda url, dest: (downloaded_urls.append(url), dest.write_bytes(b"x" * 100)),
    )
    p = nflverse.download_season(2026, nflverse_dir=raw_dir)
    assert p.exists() and len(downloaded_urls) == 1

    pbp_rows = [
        _make_pbp_fg_row(),
        _make_pbp_fg_row(
            week=6,
            game_id="2026_06_JAX_CHI",
            game_date="2026-10-18",
            start_time="09:30:00",
            time_of_day=None,
            play_id=200,
            location="Neutral",
            stadium_id="LON02",
            stadium="Tottenham Hotspur Stadium",
            home_team="CHI",
            away_team="JAX",
            posteam="CHI",
            defteam="JAX",
        ),
        _make_pbp_fg_row(
            week=11,
            game_id="2026_11_SF_ARI",
            game_date="2026-11-22",
            start_time="20:15:00",
            time_of_day=None,
            play_id=300,
            location="Neutral",
            stadium_id="MEX00",
            stadium="Estadio Azteca",
            home_team="ARI",
            away_team="SF",
            posteam="ARI",
            defteam="SF",
        ),
    ]
    pd.DataFrame(pbp_rows).to_parquet(raw_dir / "play_by_play_2026.parquet", index=False)

    kicks_path, fd_path = nflverse.build_base_tables(
        2026, 2026, nflverse_dir=raw_dir, processed_dir=proc_dir, skip_download=True
    )
    kicks = pd.read_parquet(kicks_path)
    assert fd_path.exists() and len(kicks) == 3

    gb_row = kicks[kicks["game_id"] == "2026_05_BUF_GB"].iloc[0]
    assert gb_row["metar_station"] == "GRB"
    assert gb_row["stadium_tz"] == "America/Chicago"

    lon_row = kicks[kicks["game_id"] == "2026_06_JAX_CHI"].iloc[0]
    assert pd.isna(lon_row["metar_station"])
    assert lon_row["stadium_name"] == "Tottenham Hotspur Stadium"
    assert lon_row["stadium_tz"] == "Europe/London"

    mex_row = kicks[kicks["game_id"] == "2026_11_SF_ARI"].iloc[0]
    assert pd.isna(mex_row["metar_station"])
    assert mex_row["elevation_ft"] == pytest.approx(7200.0)


def test_metar_csv_parsing_play_utc_tz_europe_kickoff_and_retractable_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Missing `sknt` and `gust` columns must not raise KeyError
    minimal_csv = "station,valid,tmpf,alti\nGRB,2026-12-13 20:53,31.0,30.10\nGRB,2026-07-04 12:00,82.0,29.90\n"
    parsed = metar._parse_iem_metar_csv(minimal_csv)
    assert parsed is not None and len(parsed) == 1
    assert np.isnan(parsed["wind_mph"].iloc[0]) and np.isnan(parsed["gust_mph"].iloc[0])
    assert metar._parse_iem_metar_csv("station,tmpf\nGRB,31.0\n") is None

    ts_iso = metar._estimate_play_utc(
        pd.Series(
            {"time_of_day": "2026-12-13T21:15:00Z", "game_date": "2026-12-13", "stadium_tz": "America/Chicago"}
        )
    )
    assert ts_iso == pd.Timestamp("2026-12-13T21:15:00Z")

    # 9:30 AM ET London game (stadium_tz=Europe/London) localizes in ET -> 13:30 UTC (NOT BST 08:30 or PM 21:30)
    ts_eur = metar._estimate_play_utc(
        pd.Series(
            {
                "time_of_day": None,
                "game_date": "2026-10-18",
                "start_time": "09:30:00",
                "stadium_tz": "Europe/London",
                "game_seconds_remaining": 3600.0,
            }
        )
    )
    assert ts_eur == pd.Timestamp("2026-10-18T13:30:00Z")

    # 4:05 PM ET West Coast game (stadium_tz=America/Los_Angeles) localizes in ET -> 20:05 UTC
    for st_str in ("16:05:00", "4:05:00"):
        ts_la = metar._estimate_play_utc(
            pd.Series(
                {
                    "time_of_day": None,
                    "game_date": "2018-10-14",
                    "start_time": st_str,
                    "stadium_tz": "America/Los_Angeles",
                    "game_seconds_remaining": 3600.0,
                }
            )
        )
        assert ts_la == pd.Timestamp("2018-10-14T20:05:00Z")

    proc_dir, metar_dir = tmp_path / "proc", tmp_path / "metar"
    proc_dir.mkdir()
    kicks_in = pd.DataFrame(
        [
            {
                "game_date": "2026-10-11",
                "start_time": "13:00:00",
                "time_of_day": "2026-10-11T18:00:00Z",
                "game_seconds_remaining": 1800.0,
                "is_outdoor": 1,
                "metar_station": "DFW",
                "stadium_tz": "America/Chicago",
                "elevation_ft": 604.0,
                "azimuth_deg": 67.0,
                "temp_nfl_clean": 75.0,
                "wind_nfl_clean": 5.0,
                "parsed_wind_dir_deg": 180.0,
            },
            {
                "game_date": "2018-10-14",
                "start_time": "13:05:00",
                "time_of_day": "2018-10-14T20:30:00Z",
                "game_seconds_remaining": 1500.0,
                "is_outdoor": 1,
                "metar_station": "LAX",
                "stadium_tz": "America/Los_Angeles",
                "elevation_ft": 130.0,
                "azimuth_deg": 0.0,
                "temp_nfl_clean": 72.0,
                "wind_nfl_clean": 4.0,
                "parsed_wind_dir_deg": 270.0,
            },
            {
                "game_date": "2026-10-11",
                "start_time": "13:00:00",
                "time_of_day": "2026-10-11T18:00:00Z",
                "game_seconds_remaining": 1800.0,
                "is_outdoor": 0,
                "metar_station": "MSP",
                "stadium_tz": "America/Chicago",
                "elevation_ft": 840.0,
                "azimuth_deg": 118.0,
                "temp_nfl_clean": np.nan,
                "wind_nfl_clean": np.nan,
                "parsed_wind_dir_deg": np.nan,
            },
        ]
    )
    kicks_in.to_parquet(proc_dir / "kicks.parquet", index=False)

    requested_stations: list[str] = []

    def _fake_fetch(station: str, **_kwargs: Any) -> Path:
        requested_stations.append(station)
        ts_val = "2026-10-11T17:53:00Z" if station == "DFW" else "2018-10-14T20:53:00Z"
        mdf = pd.DataFrame(
            [
                {
                    "station": station,
                    "valid_utc": pd.Timestamp(ts_val),
                    "tmpf": 68.0,
                    "dwpf": 50.0,
                    "relh": 52.0,
                    "drct": 180.0,
                    "wind_mph": 10.0,
                    "gust_mph": np.nan,
                    "alti": 30.0,
                    "p01i": 0.0,
                }
            ]
        )
        out = metar_dir / f"asos_{station}.parquet"
        metar_dir.mkdir(parents=True, exist_ok=True)
        mdf.to_parquet(out, index=False)
        return out

    monkeypatch.setattr(metar, "fetch_station_metar", _fake_fetch)
    monkeypatch.setattr(metar.time, "sleep", lambda _s: None)
    enriched = pd.read_parquet(metar.enrich_kicks_with_metar(processed_dir=proc_dir, metar_dir=metar_dir))

    assert requested_stations == ["DFW", "LAX"]
    assert list(enriched["metar_matched"]) == [1, 1, 0]
    assert "eff_gust_mph" not in enriched.columns
    assert enriched.loc[2, "eff_temp_f"] == 70.0 and enriched.loc[2, "crosswind_mph"] == 0.0


def test_datasets_load_enriched_checks_both_files_and_model_bundle_guards(tmp_path: Path) -> None:
    proc_dir = tmp_path / "proc"
    proc_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="kicks_enriched"):
        load_enriched_tables(proc_dir)

    pd.DataFrame([{"a": 1}]).to_parquet(proc_dir / "kicks_enriched.parquet", index=False)
    with pytest.raises(FileNotFoundError, match="fourth_downs"):
        load_enriched_tables(proc_dir)

    pd.DataFrame([{"b": 2}]).to_parquet(proc_dir / "fourth_downs.parquet", index=False)
    k_df, fd_df = load_enriched_tables(proc_dir)
    assert len(k_df) == 1 and len(fd_df) == 1

    km, gm = make_synthetic_models()
    art_dir = tmp_path / "custom_art"
    manifest_path = save_model_bundle({"kick_model": km, "game_models": gm}, artifacts_dir=art_dir)
    assert manifest_path == art_dir / "models.json"

    bad_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad_manifest["artifact_version"] = "9.9.9"
    manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported model artifact version"):
        load_model_bundle(art_dir)

    (art_dir / "models.npz").unlink()
    with pytest.raises(FileNotFoundError, match=r"models\.npz"):
        load_model_bundle(art_dir)
