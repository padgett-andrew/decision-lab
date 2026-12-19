"""Shared deterministic synthetic training-data generators for NFL 4th-down offline tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from decision_lab.studies.nfl_fourth_down.models.kicking import build_kick_feature_matrix
from decision_lab.studies.nfl_fourth_down.models.physics import (
    compute_air_density_kg_m3,
    decompose_wind_vectors,
)


def reject_non_finite(token: str) -> None:
    """`json.loads(..., parse_constant=...)` guard rejecting NaN/Infinity tokens."""
    raise ValueError(f"Non-finite JSON constant encountered: {token}")


def build_synthetic_kick_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate 162 deterministic kicks across 6 kickers & seasons 2021–2026 with balanced physics."""
    rng = np.random.default_rng(2026)
    kickers = [
        ("K01", "E.Accurate", "BAL", 0.55),
        ("K02", "S.Steady", "KC", 0.25),
        ("K03", "M.Middle", "GB", 0.05),
        ("K04", "A.Average", "BUF", -0.05),
        ("K05", "R.Rough", "CHI", -0.30),
        ("K06", "W.Wide", "DEN", -0.50),
    ]
    true_beta = np.array(
        [1.10, -0.14, -0.05, 0.04, -0.05, -0.60, -0.35, -0.14, -0.11, -0.30],
        dtype=float,
    )

    kick_rows: list[dict[str, Any]] = []
    seasons = [2021, 2022, 2023, 2024, 2025, 2026]
    idx = 0
    for s_idx, season in enumerate(seasons):
        for k_pos, (k_id, k_name, team, theta_k) in enumerate(kickers):
            n_kicks_cell = 4 if (k_pos + s_idx) % 2 == 0 else 5
            for j in range(n_kicks_cell):
                dist = float(rng.choice([36.0, 42.0, 47.0, 50.0, 53.0, 56.0, 59.0, 62.0]))
                if j == n_kicks_cell - 1:
                    dist = float(rng.choice([52.0, 55.0, 58.0, 61.0]))

                is_outdoor = 0 if (idx % 3 == 0) else 1
                elev = [10.0, 640.0, 5280.0][(idx // 2) % 3]
                if is_outdoor == 0:
                    eff_temp = 70.0
                    cw, aw = 0.0, 0.0
                    has_precip = 0
                    rho = compute_air_density_kg_m3(70.0, 48.0, 29.92, elev)
                else:
                    eff_temp = float([15.0, 28.0, 42.0, 62.0, 78.0][idx % 5])
                    wind = float([0.0, 5.0, 10.0, 16.0, 22.0][(idx // 3) % 5])
                    wdir = float([0.0, 30.0, 60.0, 90.0][idx % 4])
                    cw, aw = decompose_wind_vectors(wind, wdir, 0.0)
                    has_precip = 1 if (idx % 5 == 0) else 0
                    rho = compute_air_density_kg_m3(eff_temp, eff_temp - 10.0, 29.92, elev)

                row_df = pd.DataFrame(
                    [
                        {
                            "kick_distance": dist,
                            "season": season,
                            "is_outdoor": is_outdoor,
                            "air_density_kg_m3": rho,
                            "eff_temp_f": eff_temp,
                            "crosswind_mph": cw,
                            "axial_wind_mph": aw,
                            "has_precip": has_precip,
                        }
                    ]
                )
                x = build_kick_feature_matrix(row_df)[0]
                p_make = float(expit(x @ true_beta + theta_k))
                made = int(rng.binomial(1, p_make))
                kick_rows.append(
                    {
                        "season": season,
                        "week": (idx % 17) + 1,
                        "play_id": 100 + idx,
                        "posteam": team,
                        "kicker_player_id": k_id,
                        "kicker_player_name": k_name,
                        "kick_distance": dist,
                        "is_outdoor": is_outdoor,
                        "air_density_kg_m3": rho,
                        "eff_temp_f": eff_temp,
                        "crosswind_mph": cw,
                        "axial_wind_mph": aw,
                        "has_precip": has_precip,
                        "made": made,
                        "is_end_of_half": 1 if (dist >= 58.0 and idx % 3 == 0) else 0,
                    }
                )
                idx += 1

    fd_rows = [
        {
            "down": 4,
            "yardline_100": 41 + (k % 3),
            "play_type": play_type,
            "half_seconds_remaining": 400.0,
            "field_goal_result": fg_res,
            "is_outdoor": is_out,
            "temp_nfl_clean": temp,
        }
        for k, (is_out, temp, play_type, fg_res) in enumerate(
            [
                (0, 70.0, "field_goal", "made"),
                (0, 70.0, "punt", None),
                (1, 62.0, "field_goal", "made"),
                (1, 62.0, "punt", None),
                (1, 42.0, "field_goal", "missed"),
                (1, 42.0, "punt", None),
                (1, 28.0, "field_goal", "missed"),
                (1, 28.0, "punt", None),
            ]
        )
    ]
    return pd.DataFrame(kick_rows), pd.DataFrame(fd_rows)


def write_synthetic_pbp_parquets(tmp_path: Path, rng: np.random.Generator) -> None:
    """Write deterministic 2023–2024 synthetic nflverse PBP parquet files for DuckDB loader tests."""
    play_specs = [
        (1, 3200.0, 1400.0, 1, 10),
        (2, 2200.0, 400.0, 2, 7),
        (3, 1400.0, 1400.0, 1, 10),
        (3, 1050.0, 1050.0, 3, 6),
        (4, 600.0, 600.0, 2, 8),
        (4, 360.0, 360.0, 4, 3),
        (4, 180.0, 180.0, 1, 10),
        (4, 110.0, 110.0, 1, 10),
    ]
    for season in (2023, 2024):
        rows: list[dict[str, Any]] = []
        for g in range(40):
            game_id = f"{season}_01_AWY_HOM_{g:02d}"
            spread_line = float(rng.uniform(-9.5, 9.5))
            total_line = float(rng.uniform(39.0, 52.0))
            late_diff = float(rng.integers(-7, 8)) if (g % 2) == 0 else float(rng.choice([-18, -14, 14, 18]))
            if late_diff == 0.0:
                late_diff = 3.0 if (g % 4 == 0) else -3.0
            result = int(late_diff)
            for idx, (qtr, gsr, hsr, down, ydstogo) in enumerate(play_specs):
                home_pos = (idx + g) % 2 == 0
                posteam = "HOM" if home_pos else "AWY"
                posteam_sp = spread_line if home_pos else -spread_line
                base_diff = late_diff if home_pos else -late_diff
                sdiff = base_diff if gsr <= 240.0 else round(base_diff * 0.7 + float(rng.normal(0.0, 4.0)))
                yl = float(rng.integers(15, 85))
                pto = int(rng.integers(0, 4))
                dto = int(rng.integers(0, 4))
                logit_vwp = 0.18 * sdiff + 0.06 * posteam_sp + 0.015 * (50.0 - yl) + 0.08 * (pto - dto)
                rows.append(
                    {
                        "game_id": game_id,
                        "season": season,
                        "qtr": qtr,
                        "game_seconds_remaining": gsr,
                        "half_seconds_remaining": hsr,
                        "posteam": posteam,
                        "home_team": "HOM",
                        "away_team": "AWY",
                        "spread_line": spread_line,
                        "total_line": total_line,
                        "score_differential": float(sdiff),
                        "yardline_100": yl,
                        "posteam_timeouts_remaining": pto,
                        "defteam_timeouts_remaining": dto,
                        "down": down,
                        "ydstogo": ydstogo,
                        "result": result,
                        "vegas_wp": float(np.clip(expit(logit_vwp), 0.02, 0.98)),
                    }
                )
        pd.DataFrame(rows).to_parquet(tmp_path / f"play_by_play_{season}.parquet", index=False)


def build_synthetic_fourth_downs(rng: np.random.Generator) -> pd.DataFrame:
    """Build deterministic 2023–2024 synthetic 4th-down punts, conversions, and selection rows."""
    fd_rows: list[dict[str, Any]] = []
    for season in (2023, 2024):
        for yl in range(32, 76, 2):
            for _ in range(4):
                kick_dist = float(rng.normal(44.0, 4.0))
                is_tb = 1 if (yl - kick_dist) <= 0 else 0
                fd_rows.append(
                    {
                        "season": season,
                        "down": 4,
                        "play_type": "punt",
                        "kick_distance": kick_dist,
                        "punt_blocked": 0,
                        "touchback": is_tb,
                        "return_yards": 0.0 if is_tb else float(rng.uniform(0.0, 10.0)),
                        "yardline_100": float(yl),
                        "half_seconds_remaining": 600.0,
                        "field_goal_result": None,
                        "is_outdoor": 1,
                        "temp_nfl_clean": 55.0,
                        "first_down": np.nan,
                        "ydstogo": 10,
                        "posteam": "HOM",
                        "home_team": "HOM",
                        "spread_line": 0.0,
                        "total_line": 45.0,
                    }
                )
        for _ in range(80):
            ydstogo = int(rng.integers(1, 13))
            yl = float(rng.integers(10, 65))
            sp = float(rng.uniform(-7.0, 7.0))
            tot = float(rng.uniform(38.0, 54.0))
            implied_pts = 0.5 * (tot + sp)
            p_conv = float(expit(1.0 - 0.25 * ydstogo + 0.15 * ((implied_pts - 22.5) / 5.0)))
            fd_rows.append(
                {
                    "season": season,
                    "down": 4,
                    "play_type": str(rng.choice(["pass", "run"])),
                    "kick_distance": np.nan,
                    "punt_blocked": 0,
                    "touchback": 0,
                    "return_yards": 0.0,
                    "yardline_100": yl,
                    "half_seconds_remaining": 600.0,
                    "field_goal_result": None,
                    "is_outdoor": 1,
                    "temp_nfl_clean": 45.0,
                    "first_down": float(rng.binomial(1, p_conv)),
                    "ydstogo": ydstogo,
                    "posteam": "HOM",
                    "home_team": "HOM",
                    "spread_line": sp,
                    "total_line": tot,
                }
            )
    return pd.DataFrame(fd_rows)
