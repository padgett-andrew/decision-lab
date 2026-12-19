"""Export compact, CSP-safe JSON bundle for embedding the interactive lab in apadgett-com."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from decision_lab.schemas import NFL_SCHEMA_VERSION, NflWebBundle, write_validated_bundle
from decision_lab.studies.nfl_fourth_down.config import (
    ARTIFACTS_DIR,
    MODERN_ERA_START,
    PROCESSED_DIR,
)
from decision_lab.studies.nfl_fourth_down.export.sections import (
    TARGET_SEASON,
    _build_season_2026_explorer,
    _empirical_grid,
    _select_featured_kickers,
)
from decision_lab.studies.nfl_fourth_down.ingest.datasets import (
    load_enriched_tables,
    load_model_bundle,
)
from decision_lab.studies.nfl_fourth_down.ingest.nflverse import load_stadiums
from decision_lab.studies.nfl_fourth_down.models.ewpa import evaluate_fourth_down_decision
from decision_lab.studies.nfl_fourth_down.models.kicking import HierarchicalKickModel
from decision_lab.studies.nfl_fourth_down.models.physics import (
    DOME_REFERENCE_ELEVATION_FT,
    STANDARD_DOME_AIR_DENSITY,
)
from decision_lab.studies.nfl_fourth_down.models.types import (
    DecisionOptions,
    GameState,
    KickConditions,
)
from decision_lab.studies.nfl_fourth_down.models.win_prob import GameDecisionModels

FLAGSHIP_GAME_ID = "2026_14_BUF_GB"
FLAGSHIP_KICK_DISTANCE = 59
LONG_KICK_YARDS = 50
COLD_TWIN_TEMP_F = 35.0
FOURTH_DOWN = 4
PRECEDENT_MIN_YDSTOGO = 8
PRECEDENT_MIN_GSR = 300
PRECEDENT_COLD_TEMP_F = 40.0
TOUCHBACK_YARDLINE_100 = 80.0


def _build_flagship_inputs(gb_target: pd.Series) -> tuple[GameState, KickConditions, str]:
    smack_id = str(gb_target["kicker_player_id"])
    state = GameState(
        score_diff=float(gb_target["score_differential"]),
        game_seconds_remaining=float(gb_target["game_seconds_remaining"]),
        yardline_100=float(gb_target["yardline_100"]),
        posteam_spread=float(gb_target["spread_line"]),  # GB is home -> -2.5
        posteam_timeouts=3,  # GB had 3 timeouts BEFORE burning #1 at 3:20
        defteam_timeouts=int(gb_target["defteam_timeouts_remaining"]),
        down=FOURTH_DOWN,
        ydstogo=int(gb_target["ydstogo"]),
        total_line=float(gb_target["total_line"]) if pd.notna(gb_target["total_line"]) else 45.0,
    )
    conditions = KickConditions(
        kick_distance=float(gb_target["kick_distance"]),
        is_outdoor=1,
        temp_f=float(gb_target["eff_temp_f"]),
        wind_mph=float(gb_target["eff_wind_mph"]),
        wind_dir_deg=(None if pd.isna(gb_target["eff_wind_dir_deg"]) else float(gb_target["eff_wind_dir_deg"])),
        stadium_azimuth_deg=float(gb_target["azimuth_deg"]),
        elevation_ft=float(gb_target["elevation_ft"]),
        dewpoint_f=None if pd.isna(gb_target["metar_dwpf"]) else float(gb_target["metar_dwpf"]),
        altimeter_inhg=29.92 if pd.isna(gb_target["metar_alti"]) else float(gb_target["metar_alti"]),
        has_precip=int(gb_target["has_precip"]),
        season=TARGET_SEASON,
    )
    return state, conditions, smack_id


def _build_flagship_metar_obs(gb_target: pd.Series) -> dict[str, Any]:
    return {
        "temp_f": round(float(gb_target["eff_temp_f"]), 1),
        "dewpoint_f": round(float(gb_target["metar_dwpf"]), 1) if pd.notna(gb_target["metar_dwpf"]) else None,
        "wind_mph": round(float(gb_target["eff_wind_mph"]), 1),
        "wind_dir_deg": (
            round(float(gb_target["eff_wind_dir_deg"]), 0) if pd.notna(gb_target["eff_wind_dir_deg"]) else None
        ),
        "altimeter_inhg": (
            round(float(gb_target["metar_alti"]), 2) if pd.notna(gb_target["metar_alti"]) else 29.92
        ),
        "air_density_kg_m3": round(float(gb_target["air_density_kg_m3"]), 3),
        "air_density_pct_vs_dome": round(float(gb_target["air_density_pct_vs_dome"]), 1),
        "crosswind_mph": round(float(gb_target["crosswind_mph"]), 1),
        "axial_wind_mph": round(float(gb_target["axial_wind_mph"]), 1),
        "metar_matched": bool(gb_target["metar_matched"]),
        "raw_nflverse_weather": str(gb_target["weather"]),
    }


def _build_smack_50plus(kicks: pd.DataFrame, smack_id: str) -> list[dict[str, Any]]:
    smack_kicks = kicks[
        (kicks["season"] == TARGET_SEASON)
        & (kicks["kicker_player_id"] == smack_id)
        & (kicks["kick_distance"] >= LONG_KICK_YARDS)
    ].sort_values(["week", "play_id"])
    return [
        {
            "week": int(r["week"]),
            "date": str(r["game_date"]),
            "opponent": str(r["defteam"]),
            "stadium": str(r["stadium_name"]),
            "is_outdoor": bool(r["is_outdoor"]),
            "temp_f": round(float(r["eff_temp_f"]), 1),
            "wind_mph": round(float(r["eff_wind_mph"]), 1),
            "distance": int(r["kick_distance"]),
            "result": str(r["field_goal_result"]),
        }
        for _, r in smack_kicks.iterrows()
    ]


def _build_cold_twins(kicks: pd.DataFrame) -> list[dict[str, Any]]:
    twins_df = kicks[
        (kicks["is_outdoor"] == 1)
        & (kicks["eff_temp_f"] <= COLD_TWIN_TEMP_F)
        & (kicks["kick_distance"].between(58, 62))
    ].sort_values(["season", "week"], ascending=False)
    return [
        {
            "season": int(r["season"]),
            "week": int(r["week"]),
            "posteam": str(r["posteam"]),
            "home_team": str(r["home_team"]),
            "kicker": str(r["kicker_player_name"]),
            "distance": int(r["kick_distance"]),
            "temp_f": round(float(r["eff_temp_f"]), 1),
            "wind_mph": round(float(r["eff_wind_mph"]), 1),
            "result": str(r["field_goal_result"]),
            "qtr": int(r["qtr"]),
            "time": str(r["time"]),
            "score_diff": int(r["score_differential"]),
            "is_end_of_half": bool(r["is_end_of_half"]),
        }
        for _, r in twins_df.iterrows()
    ]


def _build_coaching_precedent(fourth_downs: pd.DataFrame) -> dict[str, Any]:
    sim_all = fourth_downs[
        (fourth_downs["season"] >= MODERN_ERA_START)
        & (fourth_downs["down"] == FOURTH_DOWN)
        & (fourth_downs["ydstogo"] >= PRECEDENT_MIN_YDSTOGO)
        & (fourth_downs["yardline_100"].between(38, 44))
        & (fourth_downs["score_differential"].between(7, 13))
        & (fourth_downs["qtr"].isin([3, 4]))
        & (fourth_downs["game_seconds_remaining"] >= PRECEDENT_MIN_GSR)
        & (fourth_downs["play_type"].isin(["punt", "field_goal", "pass", "run"]))
    ]
    sim_cold = sim_all[(sim_all["is_outdoor"] == 1) & (sim_all["temp_nfl_clean"] <= PRECEDENT_COLD_TEMP_F)]
    cold_plays = [
        {
            "season": int(r["season"]),
            "week": int(r["week"]),
            "posteam": str(r["posteam"]),
            "defteam": str(r["defteam"]),
            "qtr": int(r["qtr"]),
            "time": str(r["time"]),
            "score_diff": int(r["score_differential"]),
            "yardline_100": int(r["yardline_100"]),
            "ydstogo": int(r["ydstogo"]),
            "temp_f": round(float(r["temp_nfl_clean"]), 1),
            "wind_mph": round(float(r["wind_nfl_clean"]), 1) if pd.notna(r["wind_nfl_clean"]) else 0.0,
            "play_type": str(r["play_type"]),
            "result": str(r["field_goal_result"]) if pd.notna(r["field_goal_result"]) else None,
        }
        for _, r in sim_cold.sort_values(["season", "week"], ascending=False).iterrows()
    ]
    return {
        "all_total": int(len(sim_all)),
        "all_punts": int((sim_all["play_type"] == "punt").sum()),
        "all_fgs": int((sim_all["play_type"] == "field_goal").sum()),
        "cold_total": int(len(sim_cold)),
        "cold_punts": int((sim_cold["play_type"] == "punt").sum()),
        "cold_fgs": int((sim_cold["play_type"] == "field_goal").sum()),
        "cold_plays": cold_plays,
    }


def _build_flagship_section(
    kicks: pd.DataFrame,
    fourth_downs: pd.DataFrame,
    kick_model: HierarchicalKickModel,
    game_models: GameDecisionModels,
) -> dict[str, Any]:
    matches = kicks[(kicks["game_id"] == FLAGSHIP_GAME_ID) & (kicks["kick_distance"] == FLAGSHIP_KICK_DISTANCE)]
    if matches.empty:
        raise ValueError(
            f"Flagship play ({FLAGSHIP_GAME_ID}, {FLAGSHIP_KICK_DISTANCE}-yd FG) not found in kicks table"
        )
    gb_target = matches.iloc[0]
    state, conditions, smack_id = _build_flagship_inputs(gb_target)
    base_opts = DecisionOptions(
        kicker_id=smack_id,
        burned_timeout_to_kick=False,
        kick_distance_override=float(gb_target["kick_distance"]),
    )
    # Use canonical sea-level dome reference (10.0 ft) matching dome_equivalent_distance & apadgett-com
    dome_cond = replace(
        conditions,
        is_outdoor=0,
        temp_f=70.0,
        wind_mph=0.0,
        elevation_ft=DOME_REFERENCE_ELEVATION_FT,
    )
    pre_wp_pct = float(np.clip(float(gb_target["vegas_wp"]) * 100.0, 0.0, 100.0))
    wpa_pct = float(gb_target["vegas_wpa"]) * 100.0
    post_wp_pct = float(np.clip(pre_wp_pct + wpa_pct, 0.0, 100.0))

    return {
        "title": "Packers vs. Bills — Week 14 SNF (Dec 13, 2026)",
        "game_id": str(gb_target["game_id"]),
        "situation": "Q3 3:20 · GB leading 30–20 · 4th & 11 at BUF 41 (59-yd FG) · BUF −2.5",
        "stadium": "Lambeau Field (Green Bay, WI · KGRB ASOS)",
        "metar_obs": _build_flagship_metar_obs(gb_target),
        "realized": {
            "pre_vegas_wp_pct": round(pre_wp_pct, 2),
            "vegas_wpa_pct": round(wpa_pct, 2),
            "post_vegas_wp_pct": round(post_wp_pct, 2),
            "result": str(gb_target["field_goal_result"]),
            "desc": str(gb_target["play_desc"]),
        },
        "actual_burn_to": evaluate_fourth_down_decision(
            kick_model, game_models, state, conditions, replace(base_opts, burned_timeout_to_kick=True)
        ),
        "without_to_burn": evaluate_fourth_down_decision(kick_model, game_models, state, conditions, base_opts),
        "dome_counterfactual": evaluate_fourth_down_decision(kick_model, game_models, state, dome_cond, base_opts),
        "smack_50plus_2026": _build_smack_50plus(kicks, smack_id),
        "cold_twins": _build_cold_twins(kicks),
        "coaching_precedent": _build_coaching_precedent(fourth_downs),
    }


def _build_punt_lookup(game_models: GameDecisionModels) -> dict[str, dict[str, Any]]:
    """Build compact 19-point quantile punt landing lookup for yardlines 30..60 with true touchback rates."""
    punt_lookup: dict[str, dict[str, Any]] = {}
    for yl in range(30, 61):
        pooled_yl: list[np.ndarray] = []
        pooled_tb: list[np.ndarray] = []
        for y in range(yl - 2, yl + 3):
            if y not in game_models.punt_distributions:
                continue
            arr_y = game_models.punt_distributions[y]
            tb_y = game_models.punt_touchbacks.get(y)
            if tb_y is None or len(tb_y) != len(arr_y):
                tb_y = arr_y == TOUCHBACK_YARDLINE_100
            pooled_yl.append(arr_y)
            pooled_tb.append(np.asarray(tb_y, dtype=bool))
        arr = np.concatenate(pooled_yl) if pooled_yl else np.array([85.0], dtype=float)
        tb_flags = np.concatenate(pooled_tb) if pooled_tb else np.array([False], dtype=bool)
        qs = np.quantile(arr, np.linspace(0.05, 0.95, 19))
        punt_lookup[str(yl)] = {
            "opp_yl100_quantiles": [round(float(v), 1) for v in qs],
            "median_opp_own": round(float(100.0 - np.median(arr)), 1),
            "tb_pct": round(float(100.0 * np.mean(tb_flags)), 1),
        }
    return punt_lookup


def _build_meta_section(
    kicks: pd.DataFrame,
    kick_model: HierarchicalKickModel,
    *,
    generated_utc: str | None = None,
) -> dict[str, Any]:
    outdoor_n = int((kicks["is_outdoor"] == 1).sum())
    metar_n = int(((kicks["is_outdoor"] == 1) & (kicks["metar_matched"] == 1)).sum())
    timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ") if generated_utc is None else generated_utc
    return {
        "schema_version": NFL_SCHEMA_VERSION,
        "generated_utc": timestamp,
        "seasons": "2016–2026",
        "total_kicks": int(len(kicks)),
        "kicks_30plus": int(kick_model.train_metrics["n_kicks"]),
        "n_kickers": int(kick_model.train_metrics["n_kickers"]),
        "outdoor_kicks": outdoor_n,
        "metar_matched_outdoor_kicks": metar_n,
        "metar_match_pct": round(100.0 * metar_n / max(1, outdoor_n), 1),
        "standard_dome_air_density": STANDARD_DOME_AIR_DENSITY,
    }


def _build_validation_section(
    kicks: pd.DataFrame,
    kick_model: HierarchicalKickModel,
    game_models: GameDecisionModels,
    cov_fixed: np.ndarray,
) -> dict[str, Any]:
    return {
        "kick_train": kick_model.train_metrics,
        "kick_walkforward": kick_model.validation_metrics,
        "kick_calibration_bins": kick_model.calibration_bins,
        "wp_walkforward": game_models.wp_validation,
        "conv_walkforward": game_models.conv_validation,
        "selection_diagnostics": kick_model.selection_diagnostics,
        "empirical_modern_2021_2026": _empirical_grid(kicks, MODERN_ERA_START),
        "kick_coefficients": [
            {"name": name, "beta": round(float(b), 5), "se": round(float(np.sqrt(cov_fixed[i, i])), 5)}
            for i, (name, b) in enumerate(zip(kick_model.feature_names, kick_model.beta, strict=True))
        ],
    }


def _build_interactive_section(
    kick_model: HierarchicalKickModel,
    game_models: GameDecisionModels,
    cov_fixed: np.ndarray,
) -> dict[str, Any]:
    return {
        "kick_beta": [round(float(v), 6) for v in kick_model.beta],
        "kick_cov_fixed": [[round(float(val), 8) for val in row] for row in cov_fixed.tolist()],
        "kick_tau": round(float(kick_model.tau), 5),
        "wp_beta": [round(float(v), 6) for v in game_models.wp_beta],
        "close_finish_beta": [round(float(v), 6) for v in game_models.close_finish_beta],
        "late_to_value_wp": round(float(game_models.late_to_value_wp), 5),
        "conv_beta": [round(float(v), 6) for v in game_models.conv_beta],
        "punt_lookup": _build_punt_lookup(game_models),
        "kickers": _select_featured_kickers(kick_model),
    }


def build_web_bundle_payload(
    kick_model: HierarchicalKickModel,
    game_models: GameDecisionModels,
    kicks: pd.DataFrame,
    fourth_downs: pd.DataFrame,
    *,
    stadiums: dict[str, dict[str, Any]] | None = None,
    generated_utc: str | None = None,
) -> dict[str, Any]:
    """Assemble and contract-validate the complete NFL 4th-down JSON payload purely in memory."""
    p_fixed = len(kick_model.beta)
    cov_fixed = kick_model.cov_full[:p_fixed, :p_fixed]
    payload: dict[str, Any] = {
        "meta": _build_meta_section(kicks, kick_model, generated_utc=generated_utc),
        "flagship": _build_flagship_section(kicks, fourth_downs, kick_model, game_models),
        "validation": _build_validation_section(kicks, kick_model, game_models, cov_fixed),
        "interactive": _build_interactive_section(kick_model, game_models, cov_fixed),
        "season_2026_explorer": _build_season_2026_explorer(
            kicks, fourth_downs, kick_model, game_models, stadiums=stadiums
        ),
    }
    NflWebBundle.model_validate(payload)
    return payload


def export_web_bundle(out_path: Path, *, generated_utc: str | None = None) -> Path:
    """Load local artifacts, assemble/validate the versioned NFL bundle, and write strict minified JSON."""
    bundle = load_model_bundle(ARTIFACTS_DIR)
    kick_model: HierarchicalKickModel = bundle["kick_model"]
    game_models: GameDecisionModels = bundle["game_models"]
    kicks, fourth_downs = load_enriched_tables(PROCESSED_DIR)
    stadiums = load_stadiums()

    payload = build_web_bundle_payload(
        kick_model,
        game_models,
        kicks,
        fourth_downs,
        stadiums=stadiums,
        generated_utc=generated_utc,
    )
    write_validated_bundle(NflWebBundle, payload, out_path)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported web bundle -> {out_path} ({size_kb:.1f} KB)")
    return out_path
