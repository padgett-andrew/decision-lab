"""Export compact, CSP-safe JSON bundle for embedding the interactive lab in apadgett-com."""

from __future__ import annotations

import json
import pickle
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from decision_lab.studies.nfl_fourth_down.config import ARTIFACTS_DIR, PROCESSED_DIR
from decision_lab.studies.nfl_fourth_down.export.sections import (
    _build_season_2026_explorer,
    _empirical_grid,
    _select_featured_kickers,
)
from decision_lab.studies.nfl_fourth_down.ingest.metar import STANDARD_DOME_AIR_DENSITY
from decision_lab.studies.nfl_fourth_down.models.ewpa import evaluate_fourth_down_decision
from decision_lab.studies.nfl_fourth_down.models.kicking import HierarchicalKickModel
from decision_lab.studies.nfl_fourth_down.models.win_prob import GameDecisionModels


def export_web_bundle(out_path: Path) -> Path:
    models_path = ARTIFACTS_DIR / "models.pkl"
    if not models_path.exists():
        raise FileNotFoundError(f"{models_path} missing. Run `decision-lab nfl fit` first.")

    with models_path.open("rb") as f:
        bundle = pickle.load(f)
    kick_model: HierarchicalKickModel = bundle["kick_model"]
    game_models: GameDecisionModels = bundle["game_models"]

    kicks = pd.read_parquet(PROCESSED_DIR / "kicks_enriched.parquet")
    fourth_downs = pd.read_parquet(PROCESSED_DIR / "fourth_downs.parquet")

    # 1. Flagship case study: Packers vs Bills Week 14 2026 59-yd FG
    gb_target = kicks[
        (kicks["game_id"] == "2026_14_BUF_GB") & (kicks["kick_distance"] == 59)
    ].iloc[0]
    smack_id = str(gb_target["kicker_player_id"])

    common_gb = dict(
        kick_model=kick_model,
        game_models=game_models,
        yardline_100=int(gb_target["yardline_100"]),
        ydstogo=int(gb_target["ydstogo"]),
        score_diff=float(gb_target["score_differential"]),
        game_seconds_remaining=float(gb_target["game_seconds_remaining"]),
        posteam_spread=float(gb_target["spread_line"]),  # GB is home -> -2.5
        posteam_timeouts=3,  # GB had 3 timeouts BEFORE burning #1 at 3:20!
        defteam_timeouts=int(gb_target["defteam_timeouts_remaining"]),
        is_outdoor=1,
        temp_f=float(gb_target["eff_temp_f"]),
        wind_mph=float(gb_target["eff_wind_mph"]),
        wind_dir_deg=None
        if pd.isna(gb_target["eff_wind_dir_deg"])
        else float(gb_target["eff_wind_dir_deg"]),
        stadium_azimuth_deg=float(gb_target["azimuth_deg"]),
        elevation_ft=float(gb_target["elevation_ft"]),
        dewpoint_f=None if pd.isna(gb_target["metar_dwpf"]) else float(gb_target["metar_dwpf"]),
        altimeter_inhg=29.92 if pd.isna(gb_target["metar_alti"]) else float(gb_target["metar_alti"]),
        has_precip=int(gb_target["has_precip"]),
        season=2026,
        kicker_id=smack_id,
        kick_distance_override=float(gb_target["kick_distance"]),
        total_line=float(gb_target["total_line"]) if pd.notna(gb_target["total_line"]) else 45.0,
    )

    gb_actual_burn_to = evaluate_fourth_down_decision(**common_gb, burned_timeout_to_kick=True)
    gb_no_to = evaluate_fourth_down_decision(**common_gb, burned_timeout_to_kick=False)
    gb_dome_counterfactual = evaluate_fourth_down_decision(
        **{**common_gb, "is_outdoor": 0, "temp_f": 70.0, "wind_mph": 0.0, "elevation_ft": 840.0},
        burned_timeout_to_kick=False,
    )

    # Trey Smack's 2026 50+ yd kicks
    smack_kicks = kicks[
        (kicks["kicker_player_id"] == smack_id) & (kicks["kick_distance"] >= 50)
    ].sort_values(["week", "play_id"])
    smack_50plus = [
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

    # Cold-weather twin kicks (58-62 yds, outdoor, <= 35F, 2016-2026)
    twins_df = kicks[
        (kicks["is_outdoor"] == 1)
        & (kicks["eff_temp_f"] <= 35.0)
        & (kicks["kick_distance"].between(58, 62))
    ].sort_values(["season", "week"], ascending=False)
    cold_twins = [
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

    # Similar coaching calls (2021-2026, Q3-Q4 >5m, up 7-13, opp 38-44, 4th-and-8+)
    sim_all = fourth_downs[
        (fourth_downs["season"] >= 2021)
        & (fourth_downs["down"] == 4)
        & (fourth_downs["ydstogo"] >= 8)
        & (fourth_downs["yardline_100"].between(38, 44))
        & (fourth_downs["score_differential"].between(7, 13))
        & (fourth_downs["qtr"].isin([3, 4]))
        & (fourth_downs["game_seconds_remaining"] >= 300)
        & (fourth_downs["play_type"].isin(["punt", "field_goal", "pass", "run"]))
    ]
    sim_cold = sim_all[(sim_all["is_outdoor"] == 1) & (sim_all["temp_nfl_clean"] <= 40.0)]
    cold_precedent_plays = [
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

    # Compact punt landing table (opp_yl100 mean + empirical 15-point quantile sketch per yardline 30..60)
    punt_lookup = {}
    for yl in range(30, 61):
        pooled = [
            game_models.punt_distributions[y]
            for y in range(yl - 2, yl + 3)
            if y in game_models.punt_distributions
        ]
        arr = np.concatenate(pooled) if pooled else np.array([85.0])
        qs = np.quantile(arr, np.linspace(0.05, 0.95, 19))
        punt_lookup[str(yl)] = {
            "opp_yl100_quantiles": [round(float(v), 1) for v in qs],
            "median_opp_own": round(float(100.0 - np.median(arr)), 1),
            "tb_pct": round(float(100.0 * np.mean(arr == 80.0)), 1),
        }

    # Fixed-effects covariance submatrix (10x10) for instant client-side posterior SD & 90% CI
    p_fixed = len(kick_model.beta)
    cov_fixed = kick_model.cov_full[:p_fixed, :p_fixed]

    outdoor_n = int((kicks["is_outdoor"] == 1).sum())
    metar_n = int(((kicks["is_outdoor"] == 1) & (kicks["metar_matched"] == 1)).sum())

    payload = {
        "meta": {
            "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seasons": "2016–2026",
            "total_kicks": int(len(kicks)),
            "kicks_30plus": int(kick_model.train_metrics["n_kicks"]),
            "n_kickers": int(kick_model.train_metrics["n_kickers"]),
            "outdoor_kicks": outdoor_n,
            "metar_matched_outdoor_kicks": metar_n,
            "metar_match_pct": round(100.0 * metar_n / max(1, outdoor_n), 1),
            "standard_dome_air_density": STANDARD_DOME_AIR_DENSITY,
        },
        "flagship": {
            "title": "Packers vs. Bills — Week 14 SNF (Dec 13, 2026)",
            "game_id": str(gb_target["game_id"]),
            "situation": "Q3 3:20 · GB leading 30–20 · 4th & 11 at BUF 41 (59-yd FG) · BUF −2.5",
            "stadium": "Lambeau Field (Green Bay, WI · KGRB ASOS)",
            "metar_obs": {
                "temp_f": round(float(gb_target["eff_temp_f"]), 1),
                "dewpoint_f": (
                    round(float(gb_target["metar_dwpf"]), 1)
                    if pd.notna(gb_target["metar_dwpf"])
                    else None
                ),
                "wind_mph": round(float(gb_target["eff_wind_mph"]), 1),
                "wind_dir_deg": (
                    round(float(gb_target["eff_wind_dir_deg"]), 0)
                    if pd.notna(gb_target["eff_wind_dir_deg"])
                    else None
                ),
                "altimeter_inhg": (
                    round(float(gb_target["metar_alti"]), 2)
                    if pd.notna(gb_target["metar_alti"])
                    else 29.92
                ),
                "air_density_kg_m3": round(float(gb_target["air_density_kg_m3"]), 3),
                "air_density_pct_vs_dome": round(float(gb_target["air_density_pct_vs_dome"]), 1),
                "crosswind_mph": round(float(gb_target["crosswind_mph"]), 1),
                "axial_wind_mph": round(float(gb_target["axial_wind_mph"]), 1),
                "metar_matched": bool(gb_target["metar_matched"]),
                "raw_nflverse_weather": str(gb_target["weather"]),
            },
            "realized": {
                "pre_vegas_wp_pct": round(float(gb_target["vegas_wp"]) * 100.0, 2),
                "vegas_wpa_pct": round(float(gb_target["vegas_wpa"]) * 100.0, 2),
                "post_vegas_wp_pct": round(
                    (float(gb_target["vegas_wp"]) + float(gb_target["vegas_wpa"])) * 100.0, 2
                ),
                "result": str(gb_target["field_goal_result"]),
                "desc": str(gb_target["play_desc"]),
            },
            "actual_burn_to": gb_actual_burn_to,
            "without_to_burn": gb_no_to,
            "dome_counterfactual": gb_dome_counterfactual,
            "smack_50plus_2026": smack_50plus,
            "cold_twins": cold_twins,
            "coaching_precedent": {
                "all_total": int(len(sim_all)),
                "all_punts": int((sim_all["play_type"] == "punt").sum()),
                "all_fgs": int((sim_all["play_type"] == "field_goal").sum()),
                "cold_total": int(len(sim_cold)),
                "cold_punts": int((sim_cold["play_type"] == "punt").sum()),
                "cold_fgs": int((sim_cold["play_type"] == "field_goal").sum()),
                "cold_plays": cold_precedent_plays,
            },
        },
        "validation": {
            "kick_train": kick_model.train_metrics,
            "kick_walkforward": kick_model.validation_metrics,
            "kick_calibration_bins": kick_model.calibration_bins,
            "wp_walkforward": game_models.wp_validation,
            "conv_walkforward": game_models.conv_validation,
            "selection_diagnostics": kick_model.selection_diagnostics,
            "empirical_modern_2021_2026": _empirical_grid(kicks, 2021),
            "kick_coefficients": [
                {
                    "name": name,
                    "beta": round(float(b), 5),
                    "se": round(float(np.sqrt(cov_fixed[i, i])), 5),
                }
                for i, (name, b) in enumerate(zip(kick_model.feature_names, kick_model.beta))
            ],
        },
        "interactive": {
            "kick_beta": [round(float(v), 6) for v in kick_model.beta],
            "kick_cov_fixed": [
                [round(float(val), 8) for val in row] for row in cov_fixed.tolist()
            ],
            "kick_tau": round(float(kick_model.tau), 5),
            "wp_beta": [round(float(v), 6) for v in game_models.wp_beta],
            "close_finish_beta": [round(float(v), 6) for v in game_models.close_finish_beta],
            "late_to_value_wp": round(float(game_models.late_to_value_wp), 5),
            "conv_beta": [round(float(v), 6) for v in game_models.conv_beta],
            "punt_lookup": punt_lookup,
            "kickers": _select_featured_kickers(kick_model),
        },
        "season_2026_explorer": _build_season_2026_explorer(
            kicks, fourth_downs, kick_model, game_models
        ),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported web bundle -> {out_path} ({size_kb:.1f} KB)")
    return out_path
