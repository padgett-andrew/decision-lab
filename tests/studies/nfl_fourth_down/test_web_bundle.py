"""Standalone CI-runnable unit tests for export/web_bundle.py helpers and JSON contract."""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from decision_lab.schemas import NFL_SCHEMA_VERSION, NflWebBundle
from decision_lab.studies.nfl_fourth_down.export import web_bundle
from decision_lab.studies.nfl_fourth_down.export.sections import (
    _build_season_2026_explorer,
    _empirical_grid,
    _evaluate_explorer_kick,
    _select_featured_kickers,
)
from decision_lab.studies.nfl_fourth_down.export.web_bundle import (
    build_web_bundle_payload,
    export_web_bundle,
)
from decision_lab.studies.nfl_fourth_down.ingest.datasets import save_model_bundle
from decision_lab.studies.nfl_fourth_down.models.physics import STANDARD_DOME_AIR_DENSITY
from decision_lab.studies.nfl_fourth_down.models.types import KickConditions
from tests.helpers import reject_non_finite
from tests.studies.nfl_fourth_down.fixtures import (
    KickRowSpec,
    make_kick_row,
    make_synthetic_kicks_and_fourth_downs,
    make_synthetic_models,
)


def test_empirical_grid_contiguous_buckets_and_season_filter() -> None:
    kicks = pd.DataFrame(
        [
            {"season": 2020, "kick_distance": 52, "is_outdoor": 0, "eff_temp_f": 70.0, "made": 1},
            {"season": 2021, "kick_distance": 52, "is_outdoor": 0, "eff_temp_f": 70.0, "made": 1},
            {"season": 2023, "kick_distance": 54, "is_outdoor": 0, "eff_temp_f": 70.0, "made": 0},
            {"season": 2024, "kick_distance": 56, "is_outdoor": 1, "eff_temp_f": 62.0, "made": 1},
            # Float temperatures in previously dropped (35, 36) and (49.99, 50) gaps
            {"season": 2025, "kick_distance": 56, "is_outdoor": 1, "eff_temp_f": 35.4, "made": 1},
            {"season": 2025, "kick_distance": 56, "is_outdoor": 1, "eff_temp_f": 49.995, "made": 0},
            {"season": 2026, "kick_distance": 59, "is_outdoor": 1, "eff_temp_f": 31.0, "made": 0},
            {"season": 2026, "kick_distance": 60, "is_outdoor": 1, "eff_temp_f": 35.0, "made": 1},
        ]
    )
    grid = _empirical_grid(kicks, min_season=2021)
    assert len(grid) == 12

    by_key = {(r["distance_band"], r["environment"]): r for r in grid}
    assert by_key[("50–54 yds", "Dome / Closed")] == {
        "distance_band": "50–54 yds",
        "environment": "Dome / Closed",
        "made": 1,
        "attempts": 2,
        "make_pct": 50.0,
    }
    assert by_key[("55–57 yds", "Outdoor 36–49°F")]["attempts"] == 2
    assert by_key[("55–57 yds", "Outdoor 36–49°F")]["make_pct"] == 50.0
    assert by_key[("58–60 yds", "Outdoor <= 35°F")]["attempts"] == 2
    assert by_key[("58–60 yds", "Outdoor <= 35°F")]["make_pct"] == 50.0
    assert by_key[("58–60 yds", "Dome / Closed")]["attempts"] == 0
    assert by_key[("58–60 yds", "Dome / Closed")]["make_pct"] is None


def test_select_featured_kickers_guarantees_dedup_and_descending_sort() -> None:
    kick_model, _ = make_synthetic_models()
    kickers = _select_featured_kickers(kick_model)

    assert kickers[0]["id"] == "league_avg"
    assert kickers[1]["id"] == "__new_kicker__"
    assert kickers[1]["theta_sd"] == round(kick_model.tau, 4)

    ids = [k["id"] for k in kickers]
    assert len(ids) == len(set(ids))

    names = {k["name"] for k in kickers}
    assert "T.Smack" in names
    assert "A.Borregales" in names
    assert "R.Retired" not in names

    oe_vals = [k["fg_oe_50yd_pct"] for k in kickers[2:]]
    assert oe_vals == sorted(oe_vals, reverse=True)

    # Extra explorer kicker keys are unioned cleanly without duplicates
    with_extra = _select_featured_kickers(kick_model, extra_kicker_keys=["00-0030009", "00-0039901"])
    extra_ids = [k["id"] for k in with_extra]
    assert len(extra_ids) == len(set(extra_ids))
    assert "00-0030009" in extra_ids

    smack = next(k for k in kickers if k["name"] == "T.Smack")
    cond = KickConditions(kick_distance=59.0, is_outdoor=1, temp_f=31.0, wind_mph=6.0, season=2026)
    x_row, _, _, _ = kick_model._design_row(cond)
    cov_fixed = kick_model.cov_full[:10, :10]
    cov_bt = np.asarray(smack["cov_beta_theta"], dtype=float)
    browser_eta_var = float(x_row @ cov_fixed @ x_row) + 2.0 * float(x_row @ cov_bt) + smack["theta_sd"] ** 2
    py_post = kick_model.predict_posterior(cond, kicker_id=smack["id"])
    assert np.sqrt(browser_eta_var) == pytest.approx(py_post["eta_sd"], rel=1e-4, abs=1e-5)


def test_build_season_2026_explorer_pure_without_disk_io() -> None:
    kick_model, game_models = make_synthetic_models()
    kicks, fourth_downs = make_synthetic_kicks_and_fourth_downs()

    # Pass explicit empty stadiums dict: must use row["azimuth_deg"] with zero disk I/O
    explorer = _build_season_2026_explorer(kicks, fourth_downs, kick_model, game_models, stadiums={})
    assert len(explorer) >= 20

    ewpas = [row["ewpa_vs_punt_pct"] for row in explorer]
    assert ewpas == sorted(ewpas)

    keys = [(r["game_id"], r["qtr"], r["time"], r["kick_distance"]) for r in explorer]
    assert len(keys) == len(set(keys))

    gb_games = {r["game_id"] for r in explorer if r["posteam"] == "GB"}
    assert "2026_14_BUF_GB" in gb_games
    assert "2026_10_CHI_GB" in gb_games
    assert "2026_11_DET_GB" not in gb_games

    flagship_row = next(r for r in explorer if r["game_id"] == "2026_14_BUF_GB")
    assert flagship_row["burned_to"] is True
    assert flagship_row["timeouts_before"] == 3
    assert flagship_row["defteam_timeouts"] == 3
    assert flagship_row["elevation_ft"] == 640.0
    assert flagship_row["wind_angle_deg"] == 45.0
    assert flagship_row["has_precip"] is False
    assert flagship_row["timeout_cost_pct"] > 0.0

    # Neutral-site Wembley kick (azimuth_deg=90, wind_dir_deg=90 -> pure axial wind) must NOT be
    # overwritten by home_team's domestic stadium azimuth (JAX=24 -> mixed crosswind/axial).
    wembley_row = pd.Series(
        make_kick_row(
            KickRowSpec(
                game_id="2026_07_NE_JAX",
                week=7,
                play_id=999,
                season=2026,
                posteam="JAX",
                defteam="NE",
                home_team="JAX",
                qtr=3,
                time_str="05:00",
                score_diff=0.0,
                spread_line=0.0,
                total_line=45.0,
                yardline_100=40,
                ydstogo=8,
                kick_distance=58,
                kicker_id="00-0030001",
                kicker_name="B.Aubrey",
                result="made",
                is_outdoor=1,
                temp_f=55.0,
                wind_mph=20.0,
                wind_dir_deg=90.0,
                azimuth_deg=90.0,
                stadium_name="Wembley Stadium",
            )
        )
    )
    ev_with_stadiums = _evaluate_explorer_kick(
        wembley_row, {"JAX": {"azimuth_deg": 24.0}}, set(), kick_model, game_models
    )
    ev_without_stadiums = _evaluate_explorer_kick(wembley_row, None, set(), kick_model, game_models)
    assert ev_with_stadiums["p_make_pct"] == ev_without_stadiums["p_make_pct"]
    assert ev_with_stadiums["dome_equiv_yd"] == ev_without_stadiums["dome_equiv_yd"]
    assert ev_with_stadiums["wind_angle_deg"] == 0.0

    # Missing row azimuth_deg still falls back to stadiums[home_team]["azimuth_deg"]
    missing_az = wembley_row.copy()
    missing_az["azimuth_deg"] = np.nan
    ev_fallback = _evaluate_explorer_kick(
        missing_az, {"JAX": {"azimuth_deg": 24.0}}, set(), kick_model, game_models
    )
    assert ev_fallback["dome_equiv_yd"] != ev_with_stadiums["dome_equiv_yd"]
    assert ev_fallback["wind_angle_deg"] == 66.0


def test_build_web_bundle_payload_smack_season_filter_dome_parity_and_missing_flagship() -> None:
    kick_model, game_models = make_synthetic_models()
    kicks, fourth_downs = make_synthetic_kicks_and_fourth_downs()

    payload = build_web_bundle_payload(
        kick_model,
        game_models,
        kicks,
        fourth_downs,
        stadiums={},
        generated_utc="2026-12-19T00:00:00Z",
    )
    # Every kicker referenced by season_2026_explorer must be present in interactive.kickers
    exported_kicker_names = {k["name"] for k in payload["interactive"]["kickers"]}
    explorer_kicker_names = {p["kicker"] for p in payload["season_2026_explorer"]}
    assert explorer_kicker_names <= exported_kicker_names

    # 2025 Smack 53-yd kick in fixtures must be excluded from smack_50plus_2026
    smack_dates = [k["date"] for k in payload["flagship"]["smack_50plus_2026"]]
    assert all(d.startswith("2026-") for d in smack_dates)
    assert len(smack_dates) == 3

    # Canonical sea-level dome reference (10.0 ft) -> zero weather yardage penalty in dome counterfactual
    dome_cf = payload["flagship"]["dome_counterfactual"]
    assert dome_cf["dome_equiv_distance"] == pytest.approx(59.0, abs=0.1)
    assert dome_cf["weather_yardage_penalty"] == pytest.approx(0.0, abs=0.1)

    # Missing flagship play raises descriptive ValueError instead of IndexError
    no_flagship = kicks[kicks["game_id"] != "2026_14_BUF_GB"]
    with pytest.raises(ValueError, match="Flagship play"):
        build_web_bundle_payload(kick_model, game_models, no_flagship, fourth_downs, stadiums={})


def test_export_web_bundle_end_to_end_contract_minified_and_strict_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kick_model, game_models = make_synthetic_models()
    kicks, fourth_downs = make_synthetic_kicks_and_fourth_downs()

    artifacts_dir = tmp_path / "artifacts"
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True)

    save_model_bundle({"kick_model": kick_model, "game_models": game_models}, artifacts_dir=artifacts_dir)
    kicks.to_parquet(processed_dir / "kicks_enriched.parquet", index=False)
    fourth_downs.to_parquet(processed_dir / "fourth_downs.parquet", index=False)

    monkeypatch.setattr(web_bundle, "ARTIFACTS_DIR", artifacts_dir)
    monkeypatch.setattr(web_bundle, "PROCESSED_DIR", processed_dir)

    out_path = tmp_path / "out" / "bundle.json"
    written = export_web_bundle(out_path, generated_utc="2026-12-19T00:00:00Z")
    assert written == out_path
    assert out_path.exists()
    raw = out_path.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    assert out_path.stat().st_size < 100_000

    data = json.loads(raw, parse_constant=reject_non_finite)
    assert set(data.keys()) == {"meta", "flagship", "validation", "interactive", "season_2026_explorer"}
    assert data["meta"]["schema_version"] == NFL_SCHEMA_VERSION
    assert data["meta"]["standard_dome_air_density"] == STANDARD_DOME_AIR_DENSITY

    inter = data["interactive"]
    assert len(inter["kick_beta"]) == 10
    assert len(inter["kick_cov_fixed"]) == 10
    assert all(len(row) == 10 for row in inter["kick_cov_fixed"])

    punt_lookup = inter["punt_lookup"]
    assert set(punt_lookup.keys()) == {str(y) for y in range(30, 61)}
    for yl_key, entry in punt_lookup.items():
        qs = entry["opp_yl100_quantiles"]
        assert len(qs) == 19, f"Expected 19 quantiles for yardline {yl_key}"
        assert all(a <= b for a, b in pairwise(qs)), f"Non-monotonic quantiles at {yl_key}"

    # Tightened schema rejects NaN and bad inner row length
    bad = json.loads(raw)
    bad["interactive"]["kick_cov_fixed"][0] = [0.0] * 9
    with pytest.raises(ValueError):
        NflWebBundle.model_validate(bad)


def test_export_web_bundle_raises_when_models_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web_bundle, "ARTIFACTS_DIR", tmp_path / "missing_artifacts")
    with pytest.raises(FileNotFoundError, match=r"models\.json"):
        export_web_bundle(tmp_path / "bundle.json")
