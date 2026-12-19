"""Modular pure section builders for the NFL 4th-down web JSON bundle."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd

from decision_lab.studies.nfl_fourth_down.models.ewpa import evaluate_fourth_down_decision
from decision_lab.studies.nfl_fourth_down.models.kicking import HierarchicalKickModel
from decision_lab.studies.nfl_fourth_down.models.types import (
    DecisionOptions,
    GameState,
    KickConditions,
)
from decision_lab.studies.nfl_fourth_down.models.win_prob import GameDecisionModels

WARM_OUTDOOR_TEMP_F = 50.0
COLD_OUTDOOR_TEMP_F = 35.0
TARGET_SEASON = 2026
MIN_FEATURED_ATTEMPTS = 15
MIN_EXPLORER_GSR = 180
MIN_GRAY_ZONE_YL = 35
MAX_GRAY_ZONE_YL = 46


def _empirical_grid(kicks: pd.DataFrame, min_season: int) -> list[dict[str, Any]]:
    sub = kicks[kicks["season"] >= min_season]
    rows: list[dict[str, Any]] = []
    for d_lo, d_hi, d_label in [(50, 54, "50–54 yds"), (55, 57, "55–57 yds"), (58, 60, "58–60 yds")]:
        dsub = sub[sub["kick_distance"].between(d_lo, d_hi)]
        outdoor = dsub["is_outdoor"] == 1
        temp = dsub["eff_temp_f"]
        for env_label, mask in [
            ("Dome / Closed", dsub["is_outdoor"] == 0),
            ("Outdoor >= 50°F", outdoor & (temp >= WARM_OUTDOOR_TEMP_F)),
            ("Outdoor 36–49°F", outdoor & (temp > COLD_OUTDOOR_TEMP_F) & (temp < WARM_OUTDOOR_TEMP_F)),
            ("Outdoor <= 35°F", outdoor & (temp <= COLD_OUTDOOR_TEMP_F)),
        ]:
            grp = dsub[mask]
            n = int(len(grp))
            m = int(grp["made"].sum())
            rows.append(
                {
                    "distance_band": d_label,
                    "environment": env_label,
                    "made": m,
                    "attempts": n,
                    "make_pct": round(100.0 * m / n, 1) if n else None,
                }
            )
    return rows


def _select_featured_kickers(
    kick_model: HierarchicalKickModel,
    *,
    extra_kicker_keys: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    km = kick_model.kicker_meta.copy()
    p_fixed = len(kick_model.beta)
    zero_cross = [0.0] * p_fixed

    active_2026 = km[(km["last_season"] == TARGET_SEASON) & (km["attempts"] >= MIN_FEATURED_ATTEMPTS)].copy()
    smack_rows = km[km["kicker_name"].fillna("").str.contains("Smack", case=False)]
    borr_rows = km[km["kicker_name"].fillna("").str.contains("Borregales", case=False)]
    extra_keys = set(extra_kicker_keys) if extra_kicker_keys else set()
    extra_rows = km[km["kicker_key"].isin(extra_keys)] if extra_keys else km.iloc[0:0]

    picks = pd.concat(
        [
            smack_rows,
            borr_rows,
            extra_rows,
            active_2026.sort_values("fg_over_expected_50yd_pct", ascending=False).head(6),
            active_2026.sort_values("attempts", ascending=False).head(6),
        ]
    ).drop_duplicates(subset=["kicker_key"])

    out: list[dict[str, Any]] = [
        {
            "id": "league_avg",
            "name": "League Average (2026)",
            "team": "NFL",
            "attempts": int(kick_model.train_metrics["n_kicks"]),
            "attempts_50plus": 0,
            "theta_mean": 0.0,
            "theta_sd": 0.0,
            "cov_beta_theta": list(zero_cross),
            "fg_oe_50yd_pct": 0.0,
            "note": "Population mean fixed-effects prediction",
        },
        {
            "id": "__new_kicker__",
            "name": "Unseen Rookie Prior",
            "team": "NFL",
            "attempts": 0,
            "attempts_50plus": 0,
            "theta_mean": 0.0,
            "theta_sd": round(kick_model.tau, 4),
            "cov_beta_theta": list(zero_cross),
            "fg_oe_50yd_pct": 0.0,
            "note": "Draws from hierarchical prior N(0, tau²)",
        },
    ]
    for _, r in picks.sort_values("fg_over_expected_50yd_pct", ascending=False).iterrows():
        k_key = str(r["kicker_key"])
        k_idx = kick_model.kicker_to_idx.get(k_key)
        if k_idx is not None:
            cov_bt = [round(float(val), 8) for val in kick_model.cov_full[:p_fixed, p_fixed + k_idx].tolist()]
        else:
            cov_bt = list(zero_cross)
        out.append(
            {
                "id": k_key,
                "name": str(r["kicker_name"]),
                "team": str(r["last_team"]),
                "attempts": int(r["attempts"]),
                "attempts_50plus": int(r["attempts_50plus"]),
                "theta_mean": round(float(r["theta_mean"]), 4),
                "theta_sd": round(float(r["theta_sd"]), 4),
                "cov_beta_theta": cov_bt,
                "fg_oe_50yd_pct": round(float(r["fg_over_expected_50yd_pct"]), 2),
                "note": f"{int(r['made'])}/{int(r['attempts'])} career FGs (30+ yds)",
            }
        )
    return out


def _build_timeout_lookup(fourth_downs: pd.DataFrame) -> set[tuple[str, int, str, str]]:
    """Build lookup of pre-play offensive timeouts in the target season."""
    fd26 = fourth_downs[(fourth_downs["season"] == TARGET_SEASON) & (fourth_downs["timeout"] == 1)]
    return {
        (str(tr["game_id"]), int(tr["qtr"]), str(tr["time"]), str(tr["timeout_team"])) for _, tr in fd26.iterrows()
    }


def _resolve_kicker_key(row: pd.Series) -> str | None:
    """Resolve kicker key matching HierarchicalKickModel (`kicker_player_id` -> `kicker_player_name`)."""
    if pd.notna(row["kicker_player_id"]):
        return str(row["kicker_player_id"])
    if pd.notna(row["kicker_player_name"]):
        return str(row["kicker_player_name"])
    return None


def _relative_wind_angle_deg(wind_dir_deg: float | None, azimuth_deg: float, is_outdoor: int) -> float | None:
    """Fold compass wind angle relative to field azimuth into acute [0, 90] degrees (None if indoor/unknown)."""
    if not is_outdoor or wind_dir_deg is None or pd.isna(wind_dir_deg):
        return None
    raw_delta = (float(wind_dir_deg) - float(azimuth_deg)) % 180.0
    return round(min(raw_delta, 180.0 - raw_delta), 1)


def _resolve_explorer_kicker_keys(kicks: pd.DataFrame, explorer_plays: list[dict[str, Any]]) -> set[str]:
    """Return every model `kicker_key` referenced by the selected explorer plays."""
    if not explorer_plays:
        return set()
    play_keys = {
        (str(rec["game_id"]), int(rec["qtr"]), str(rec["time"]), int(rec["kick_distance"]))
        for rec in explorer_plays
    }
    k26 = kicks[kicks["season"] == TARGET_SEASON]
    resolved: set[str] = set()
    for _, row in k26.iterrows():
        key = (str(row["game_id"]), int(row["qtr"]), str(row["time"]), int(row["kick_distance"]))
        if key in play_keys:
            kicker_key = _resolve_kicker_key(row)
            if kicker_key is not None:
                resolved.add(kicker_key)
    return resolved


def _evaluate_explorer_kick(
    row: pd.Series,
    stadiums: dict[str, dict[str, Any]] | None,
    to_set: set[tuple[str, int, str, str]],
    kick_model: HierarchicalKickModel,
    game_models: GameDecisionModels,
) -> dict[str, Any]:
    """Evaluate a single 2026 gray-zone kick and return its web explorer record."""
    yl = int(row["yardline_100"])
    sp = float(row["spread_line"]) if pd.notna(row["spread_line"]) else 0.0
    posteam_spread = sp if row["posteam"] == row["home_team"] else -sp
    tot_line = float(row["total_line"]) if pd.notna(row["total_line"]) else 45.0
    burned_to = (str(row["game_id"]), int(row["qtr"]), str(row["time"]), str(row["posteam"])) in to_set
    to_rem = int(row["posteam_timeouts_remaining"]) if pd.notna(row["posteam_timeouts_remaining"]) else 2
    to_before = min(3, to_rem + 1) if burned_to else to_rem
    def_to = int(row["defteam_timeouts_remaining"]) if pd.notna(row["defteam_timeouts_remaining"]) else 3
    ydstogo = int(row["ydstogo"]) if pd.notna(row["ydstogo"]) else 8
    is_outdoor = int(row["is_outdoor"])
    elevation_ft = float(row["elevation_ft"])
    wind_dir_deg = None if pd.isna(row["eff_wind_dir_deg"]) else float(row["eff_wind_dir_deg"])
    has_precip = int(row["has_precip"])

    row_az = row.get("azimuth_deg")
    if pd.notna(row_az):
        azimuth_deg = float(row_az)
    elif stadiums is not None and str(row["home_team"]) in stadiums:
        azimuth_deg = float(stadiums[str(row["home_team"])].get("azimuth_deg", 0.0))
    else:
        azimuth_deg = 0.0

    state = GameState(
        score_diff=float(row["score_differential"]),
        game_seconds_remaining=float(row["game_seconds_remaining"]),
        yardline_100=float(yl),
        posteam_spread=posteam_spread,
        posteam_timeouts=to_before,
        defteam_timeouts=def_to,
        down=4,
        ydstogo=ydstogo,
        total_line=tot_line,
    )
    conditions = KickConditions(
        kick_distance=float(row["kick_distance"]),
        is_outdoor=is_outdoor,
        temp_f=float(row["eff_temp_f"]),
        wind_mph=float(row["eff_wind_mph"]),
        wind_dir_deg=wind_dir_deg,
        stadium_azimuth_deg=azimuth_deg,
        elevation_ft=elevation_ft,
        dewpoint_f=None if pd.isna(row["metar_dwpf"]) else float(row["metar_dwpf"]),
        altimeter_inhg=29.92 if pd.isna(row["metar_alti"]) else float(row["metar_alti"]),
        has_precip=has_precip,
        season=TARGET_SEASON,
    )
    options = DecisionOptions(
        kicker_id=_resolve_kicker_key(row),
        burned_timeout_to_kick=burned_to,
        kick_distance_override=float(row["kick_distance"]),
    )
    ev = evaluate_fourth_down_decision(kick_model, game_models, state, conditions, options)

    return {
        "game_id": str(row["game_id"]),
        "week": int(row["week"]),
        "date": str(row["game_date"]),
        "posteam": str(row["posteam"]),
        "defteam": str(row["defteam"]),
        "home_team": str(row["home_team"]),
        "qtr": int(row["qtr"]),
        "time": str(row["time"]),
        "score_diff": int(row["score_differential"]),
        "posteam_spread": round(posteam_spread, 1),
        "total_line": round(tot_line, 1),
        "yardline_100": yl,
        "ydstogo": ydstogo,
        "kick_distance": int(row["kick_distance"]),
        "kicker": str(row["kicker_player_name"]),
        "result": str(row["field_goal_result"]),
        "is_outdoor": bool(is_outdoor),
        "temp_f": round(float(row["eff_temp_f"]), 1),
        "wind_mph": round(float(row["eff_wind_mph"]), 1),
        "wind_angle_deg": _relative_wind_angle_deg(wind_dir_deg, azimuth_deg, is_outdoor),
        "elevation_ft": round(elevation_ft, 1),
        "has_precip": bool(has_precip),
        "timeouts_before": to_before,
        "defteam_timeouts": def_to,
        "burned_to": burned_to,
        "p_make_pct": round(ev["p_make"]["mean"] * 100.0, 1),
        "dome_equiv_yd": ev["dome_equiv_distance"],
        "ewpa_vs_punt_pct": ev["ewpa"]["kick_vs_punt_pct"],
        "breakeven_pct": (
            ev["ewpa"]["breakeven_burn_to_pct"] if burned_to else ev["ewpa"]["breakeven_keep_to_pct"]
        ),
        "timeout_cost_pct": ev["ewpa"]["timeout_cost_wp_pct"],
        "recommended": ev["ewpa"]["recommended"],
        "realized_vegas_wpa_pct": (
            round(float(row["vegas_wpa"]) * 100.0, 2) if pd.notna(row["vegas_wpa"]) else None
        ),
    }


def _select_explorer_plays(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep all GB plays plus the 20 worst and 12 best EWPA plays, deduplicated and sorted."""
    records.sort(key=lambda x: x["ewpa_vs_punt_pct"])
    gb_plays = [r for r in records if r["posteam"] == "GB"]
    candidates = gb_plays + records[:20] + records[-12:]
    seen: set[tuple[str, int, str, int]] = set()
    selected: list[dict[str, Any]] = []
    for rec in candidates:
        key = (str(rec["game_id"]), int(rec["qtr"]), str(rec["time"]), int(rec["kick_distance"]))
        if key not in seen:
            seen.add(key)
            selected.append(rec)
    selected.sort(key=lambda x: x["ewpa_vs_punt_pct"])
    return selected


def _build_season_2026_explorer(
    kicks: pd.DataFrame,
    fourth_downs: pd.DataFrame,
    kick_model: HierarchicalKickModel,
    game_models: GameDecisionModels,
    *,
    stadiums: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate gray-zone 2026 4th-down FG attempts (52–63 yds, non-end-of-half)."""
    to_set = _build_timeout_lookup(fourth_downs)

    k26 = kicks[
        (kicks["season"] == TARGET_SEASON)
        & (kicks["kick_distance"].between(52, 63))
        & (kicks["is_end_of_half"] == 0)
        & (kicks["game_seconds_remaining"] >= MIN_EXPLORER_GSR)
        & (kicks["score_differential"].between(-14, 14))
        & (kicks["yardline_100"].between(MIN_GRAY_ZONE_YL, MAX_GRAY_ZONE_YL))
    ]
    records = [
        _evaluate_explorer_kick(row, stadiums, to_set, kick_model, game_models) for _, row in k26.iterrows()
    ]
    return _select_explorer_plays(records)
