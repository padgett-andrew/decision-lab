"""Modular section builders for the NFL 4th-down web JSON bundle."""

from __future__ import annotations

import pandas as pd

from decision_lab.studies.nfl_fourth_down.ingest.nflverse import load_stadiums
from decision_lab.studies.nfl_fourth_down.models.ewpa import evaluate_fourth_down_decision
from decision_lab.studies.nfl_fourth_down.models.kicking import HierarchicalKickModel
from decision_lab.studies.nfl_fourth_down.models.win_prob import GameDecisionModels


def _empirical_grid(kicks: pd.DataFrame, min_season: int) -> list[dict]:
    sub = kicks[kicks["season"] >= min_season]
    rows = []
    for d_lo, d_hi, d_label in [(50, 54, "50–54 yds"), (55, 57, "55–57 yds"), (58, 60, "58–60 yds")]:
        dsub = sub[sub["kick_distance"].between(d_lo, d_hi)]
        for env_label, mask in [
            ("Dome / Closed", dsub["is_outdoor"] == 0),
            ("Outdoor >= 50°F", (dsub["is_outdoor"] == 1) & (dsub["eff_temp_f"] >= 50)),
            ("Outdoor 36–49°F", (dsub["is_outdoor"] == 1) & (dsub["eff_temp_f"].between(36, 49.99))),
            ("Outdoor <= 35°F", (dsub["is_outdoor"] == 1) & (dsub["eff_temp_f"] <= 35)),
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


def _select_featured_kickers(kick_model: HierarchicalKickModel) -> list[dict]:
    km = kick_model.kicker_meta.copy()
    p_fixed = len(kick_model.beta)
    zero_cross = [0.0] * p_fixed

    # Always include Trey Smack + active 2026 kickers with solid volume or top/bottom skill
    active_2026 = km[(km["last_season"] == 2026) & (km["attempts"] >= 15)].copy()
    smack_rows = km[km["kicker_name"].fillna("").str.contains("Smack", case=False)]
    borr_rows = km[km["kicker_name"].fillna("").str.contains("Borregales", case=False)]

    # Top 6 by attempts + top 6 by skill + Smack & Borregales
    picks = pd.concat(
        [
            smack_rows,
            borr_rows,
            active_2026.sort_values("fg_over_expected_50yd_pct", ascending=False).head(6),
            active_2026.sort_values("attempts", ascending=False).head(6),
        ]
    ).drop_duplicates(subset=["kicker_key"])

    out = [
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
            cov_bt = [
                round(float(val), 8)
                for val in kick_model.cov_full[:p_fixed, p_fixed + k_idx].tolist()
            ]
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


def _build_season_2026_explorer(
    kicks: pd.DataFrame,
    fourth_downs: pd.DataFrame,
    kick_model: HierarchicalKickModel,
    game_models: GameDecisionModels,
) -> list[dict]:
    """Evaluate gray-zone 2026 4th-down FG attempts (52–63 yds, non-end-of-half) + notable punts."""
    stadiums = load_stadiums()
    # Build lookup of pre-play timeouts in 2026 to detect plays preceded by an offensive timeout
    fd26 = fourth_downs[fourth_downs["season"] == 2026].copy()
    to_set = set()
    to_rows = fd26[fd26["timeout"] == 1]
    for _, tr in to_rows.iterrows():
        to_set.add((tr["game_id"], int(tr["qtr"]), str(tr["time"]), str(tr["timeout_team"])))

    k26 = kicks[
        (kicks["season"] == 2026)
        & (kicks["kick_distance"].between(52, 63))
        & (kicks["is_end_of_half"] == 0)
        & (kicks["game_seconds_remaining"] >= 180)
        & (kicks["score_differential"].between(-14, 14))
    ].copy()

    records = []
    for _, r in k26.iterrows():
        yl = int(r["yardline_100"])
        if not (35 <= yl <= 46):
            continue
        sp = float(r["spread_line"]) if pd.notna(r["spread_line"]) else 0.0
        posteam_spread = sp if r["posteam"] == r["home_team"] else -sp
        tot_line = float(r["total_line"]) if pd.notna(r["total_line"]) else 45.0
        burned_to = (r["game_id"], int(r["qtr"]), str(r["time"]), str(r["posteam"])) in to_set
        to_rem = (
            int(r["posteam_timeouts_remaining"])
            if pd.notna(r["posteam_timeouts_remaining"])
            else 2
        )
        to_before = min(3, to_rem + 1) if burned_to else to_rem
        def_to = (
            int(r["defteam_timeouts_remaining"])
            if pd.notna(r["defteam_timeouts_remaining"])
            else 3
        )
        st_info = stadiums.get(str(r["home_team"]), {})
        ev = evaluate_fourth_down_decision(
            kick_model=kick_model,
            game_models=game_models,
            yardline_100=yl,
            ydstogo=int(r["ydstogo"]) if pd.notna(r["ydstogo"]) else 8,
            score_diff=float(r["score_differential"]),
            game_seconds_remaining=float(r["game_seconds_remaining"]),
            posteam_spread=posteam_spread,
            posteam_timeouts=to_before,
            defteam_timeouts=def_to,
            is_outdoor=int(r["is_outdoor"]),
            temp_f=float(r["eff_temp_f"]),
            wind_mph=float(r["eff_wind_mph"]),
            wind_dir_deg=None if pd.isna(r["eff_wind_dir_deg"]) else float(r["eff_wind_dir_deg"]),
            stadium_azimuth_deg=float(st_info.get("azimuth_deg", 0.0)),
            elevation_ft=float(r["elevation_ft"]),
            dewpoint_f=None if pd.isna(r["metar_dwpf"]) else float(r["metar_dwpf"]),
            altimeter_inhg=29.92 if pd.isna(r["metar_alti"]) else float(r["metar_alti"]),
            has_precip=int(r["has_precip"]),
            season=2026,
            kicker_id=str(r["kicker_player_id"]) if pd.notna(r["kicker_player_id"]) else None,
            burned_timeout_to_kick=burned_to,
            kick_distance_override=float(r["kick_distance"]),
            total_line=tot_line,
        )
        records.append(
            {
                "game_id": str(r["game_id"]),
                "week": int(r["week"]),
                "date": str(r["game_date"]),
                "posteam": str(r["posteam"]),
                "defteam": str(r["defteam"]),
                "home_team": str(r["home_team"]),
                "qtr": int(r["qtr"]),
                "time": str(r["time"]),
                "score_diff": int(r["score_differential"]),
                "posteam_spread": round(posteam_spread, 1),
                "total_line": round(tot_line, 1),
                "yardline_100": yl,
                "ydstogo": int(r["ydstogo"]) if pd.notna(r["ydstogo"]) else 8,
                "kick_distance": int(r["kick_distance"]),
                "kicker": str(r["kicker_player_name"]),
                "result": str(r["field_goal_result"]),
                "is_outdoor": bool(r["is_outdoor"]),
                "temp_f": round(float(r["eff_temp_f"]), 1),
                "wind_mph": round(float(r["eff_wind_mph"]), 1),
                "burned_to": burned_to,
                "p_make_pct": round(ev["p_make"]["mean"] * 100.0, 1),
                "dome_equiv_yd": ev["dome_equiv_distance"],
                "ewpa_vs_punt_pct": ev["ewpa"]["kick_vs_punt_pct"],
                "breakeven_pct": (
                    ev["ewpa"]["breakeven_burn_to_pct"]
                    if burned_to
                    else ev["ewpa"]["breakeven_keep_to_pct"]
                ),
                "timeout_cost_pct": ev["ewpa"]["timeout_cost_wp_pct"],
                "recommended": ev["ewpa"]["recommended"],
                "realized_vegas_wpa_pct": (
                    round(float(r["vegas_wpa"]) * 100.0, 2) if pd.notna(r["vegas_wpa"]) else None
                ),
            }
        )

    # Sort by most negative EWPA first, keep up to 48 high-signal plays (always include all GB plays)
    records.sort(key=lambda x: x["ewpa_vs_punt_pct"])
    gb_plays = [r for r in records if r["posteam"] == "GB"]
    worst_20 = records[:20]
    best_12 = records[-12:]
    seen = set()
    selected = []
    for r in gb_plays + worst_20 + best_12:
        key = (r["game_id"], r["qtr"], r["time"], r["kick_distance"])
        if key not in seen:
            seen.add(key)
            selected.append(r)
    selected.sort(key=lambda x: x["ewpa_vs_punt_pct"])
    return selected
