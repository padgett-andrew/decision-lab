"""Disk and DuckDB dataset loaders and versioned JSON+NPZ model artifact persistence."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from decision_lab.studies.nfl_fourth_down.config import (
    ARTIFACTS_DIR,
    END_SEASON,
    NFLVERSE_DIR,
    PROCESSED_DIR,
    START_SEASON,
)
from decision_lab.studies.nfl_fourth_down.ingest.io_utils import atomic_write_text
from decision_lab.studies.nfl_fourth_down.models.kicking import HierarchicalKickModel
from decision_lab.studies.nfl_fourth_down.models.win_prob import GameDecisionModels

MODEL_ARTIFACT_VERSION = "1.0.0"
MODEL_MANIFEST_FILENAME = "models.json"
MODEL_ARRAYS_FILENAME = "models.npz"

_WP_PLAYS_SQL = """
SELECT
    season,
    score_differential,
    game_seconds_remaining,
    half_seconds_remaining,
    yardline_100,
    CASE WHEN posteam = home_team THEN spread_line ELSE -spread_line END AS posteam_spread,
    COALESCE(total_line, 45.0) AS total_line,
    posteam_timeouts_remaining,
    defteam_timeouts_remaining,
    down,
    ydstogo,
    CASE
        WHEN posteam = home_team AND result > 0 THEN 1
        WHEN posteam = away_team AND result < 0 THEN 1
        ELSE 0
    END AS posteam_won,
    vegas_wp
FROM read_parquet($1, union_by_name=true)
WHERE down IN (1, 2, 3, 4)
  AND qtr IN (1, 2, 3, 4)
  AND result IS NOT NULL AND result != 0
  AND score_differential IS NOT NULL
  AND game_seconds_remaining IS NOT NULL
  AND half_seconds_remaining IS NOT NULL
  AND yardline_100 IS NOT NULL
  AND spread_line IS NOT NULL
  AND posteam_timeouts_remaining IS NOT NULL
  AND defteam_timeouts_remaining IS NOT NULL
  AND ydstogo IS NOT NULL
"""

_CLOSE_FINISH_SQL = """
WITH late_state AS (
    SELECT game_id, MIN(ABS(score_differential)) AS min_abs_diff_final_4m
    FROM read_parquet($1, union_by_name=true)
    WHERE qtr = 4 AND game_seconds_remaining BETWEEN 60 AND 240
      AND score_differential IS NOT NULL
    GROUP BY game_id
)
SELECT
    p.game_seconds_remaining AS gsr,
    p.score_differential AS sdiff,
    CASE WHEN p.posteam = p.home_team THEN p.spread_line ELSE -p.spread_line END AS sp,
    CASE WHEN l.min_abs_diff_final_4m <= 8 THEN 1.0 ELSE 0.0 END AS close_finish
FROM read_parquet($1, union_by_name=true) p
JOIN late_state l USING (game_id)
WHERE p.qtr IN (3, 4)
  AND p.game_seconds_remaining BETWEEN 241 AND 1800
  AND p.down IN (1, 2, 3, 4)
  AND p.score_differential IS NOT NULL
  AND p.spread_line IS NOT NULL
"""

_LATE_Q4_SQL = """
SELECT
    score_differential AS sdiff,
    yardline_100 AS yl,
    game_seconds_remaining AS gsr,
    CASE WHEN posteam = home_team THEN spread_line ELSE -spread_line END AS sp,
    posteam_timeouts_remaining AS pto,
    defteam_timeouts_remaining AS dto,
    vegas_wp
FROM read_parquet($1, union_by_name=true)
WHERE qtr = 4 AND game_seconds_remaining BETWEEN 60 AND 240
  AND ABS(score_differential) <= 8
  AND down = 1 AND ydstogo = 10
  AND vegas_wp IS NOT NULL
  AND spread_line IS NOT NULL
"""


def load_wp_training_datasets(
    start_season: int = START_SEASON,
    end_season: int = END_SEASON,
    nflverse_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Query cached nflverse parquet archives for WP, close-finish, and late-Q4 timeout datasets."""
    base_dir = NFLVERSE_DIR if nflverse_dir is None else nflverse_dir
    parquet_files = [str(base_dir / f"play_by_play_{s}.parquet") for s in range(start_season, end_season + 1)]
    con = duckdb.connect()
    try:
        wp_plays = con.execute(_WP_PLAYS_SQL, [parquet_files]).df()
        close_finish_plays = con.execute(_CLOSE_FINISH_SQL, [parquet_files]).df()
        late_q4_plays = con.execute(_LATE_Q4_SQL, [parquet_files]).df()
    finally:
        con.close()
    return wp_plays, close_finish_plays, late_q4_plays


def load_enriched_tables(processed_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load locally cached enriched kicks and 4th-down tables from parquet."""
    base_dir = PROCESSED_DIR if processed_dir is None else processed_dir
    kicks_path = base_dir / "kicks_enriched.parquet"
    fd_path = base_dir / "fourth_downs.parquet"
    if not kicks_path.exists():
        raise FileNotFoundError(
            f"{kicks_path} missing. Run `decision-lab nfl ingest && decision-lab nfl enrich-metar` first."
        )
    if not fd_path.exists():
        raise FileNotFoundError(f"{fd_path} missing. Run `decision-lab nfl ingest` first.")
    return pd.read_parquet(kicks_path), pd.read_parquet(fd_path)


def _atomic_write_npz(arrays: dict[str, np.ndarray], dest: Path) -> Path:
    """Persist NumPy arrays atomically to compressed NPZ without pickle."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("wb") as f:
            np.savez_compressed(f, **arrays)  # type: ignore[arg-type]
        tmp_path.replace(dest)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return dest


def save_model_bundle(bundle: dict[str, Any], artifacts_dir: Path | None = None) -> Path:
    """Persist fitted model dataclasses safely as versioned JSON manifest + compressed NPZ arrays."""
    base_dir = ARTIFACTS_DIR if artifacts_dir is None else artifacts_dir
    base_dir.mkdir(parents=True, exist_ok=True)

    kick_model: HierarchicalKickModel = bundle["kick_model"]
    game_models: GameDecisionModels = bundle["game_models"]

    punt_yardlines = sorted(game_models.punt_distributions.keys())
    arrays: dict[str, np.ndarray] = {
        "kick_beta": np.asarray(kick_model.beta, dtype=np.float64),
        "kick_theta": np.asarray(kick_model.theta, dtype=np.float64),
        "kick_cov_full": np.asarray(kick_model.cov_full, dtype=np.float64),
        "wp_beta": np.asarray(game_models.wp_beta, dtype=np.float64),
        "close_finish_beta": np.asarray(game_models.close_finish_beta, dtype=np.float64),
        "conv_beta": np.asarray(game_models.conv_beta, dtype=np.float64),
    }
    for yl in punt_yardlines:
        dist_arr = np.asarray(game_models.punt_distributions[yl], dtype=np.float64)
        arrays[f"punt_dist_{yl}"] = dist_arr
        tb_arr = game_models.punt_touchbacks.get(yl)
        if tb_arr is not None:
            arrays[f"punt_tb_{yl}"] = np.asarray(tb_arr, dtype=np.bool_)

    kicker_meta_df = kick_model.kicker_meta
    manifest: dict[str, Any] = {
        "artifact_version": MODEL_ARTIFACT_VERSION,
        "kick_model": {
            "tau": float(kick_model.tau),
            "kicker_to_idx": {str(k): int(v) for k, v in kick_model.kicker_to_idx.items()},
            "kicker_meta_columns": list(kicker_meta_df.columns),
            "kicker_meta_records": json.loads(kicker_meta_df.to_json(orient="records")),
            "feature_names": list(kick_model.feature_names),
            "train_metrics": kick_model.train_metrics,
            "validation_metrics": kick_model.validation_metrics,
            "calibration_bins": kick_model.calibration_bins,
            "selection_diagnostics": kick_model.selection_diagnostics,
        },
        "game_models": {
            "wp_feature_names": list(game_models.wp_feature_names),
            "wp_validation": game_models.wp_validation,
            "late_to_value_wp": float(game_models.late_to_value_wp),
            "punt_yardlines": punt_yardlines,
            "punt_touchback_yardlines": sorted(yl for yl in punt_yardlines if yl in game_models.punt_touchbacks),
            "conv_validation": game_models.conv_validation,
        },
    }

    _atomic_write_npz(arrays, base_dir / MODEL_ARRAYS_FILENAME)
    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return atomic_write_text(manifest_text, base_dir / MODEL_MANIFEST_FILENAME)


def load_model_bundle(artifacts_dir: Path | None = None) -> dict[str, Any]:
    """Load locally fitted JSON+NPZ model artifacts generated by `decision-lab nfl fit`."""
    base_dir = ARTIFACTS_DIR if artifacts_dir is None else artifacts_dir
    manifest_path = base_dir / MODEL_MANIFEST_FILENAME
    arrays_path = base_dir / MODEL_ARRAYS_FILENAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} missing. Run `decision-lab nfl fit` first.")
    if not arrays_path.exists():
        raise FileNotFoundError(f"{arrays_path} missing. Run `decision-lab nfl fit` first.")

    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    version = manifest.get("artifact_version")
    if version != MODEL_ARTIFACT_VERSION:
        raise ValueError(
            f"Unsupported model artifact version {version!r} (expected {MODEL_ARTIFACT_VERSION!r}). "
            "Re-run `decision-lab nfl fit`."
        )

    km_meta = manifest["kick_model"]
    gm_meta = manifest["game_models"]
    with np.load(arrays_path, allow_pickle=False) as npz:
        kick_beta = np.asarray(npz["kick_beta"], dtype=np.float64)
        kick_theta = np.asarray(npz["kick_theta"], dtype=np.float64)
        kick_cov_full = np.asarray(npz["kick_cov_full"], dtype=np.float64)
        wp_beta = np.asarray(npz["wp_beta"], dtype=np.float64)
        close_finish_beta = np.asarray(npz["close_finish_beta"], dtype=np.float64)
        conv_beta = np.asarray(npz["conv_beta"], dtype=np.float64)

        punt_dists: dict[int, np.ndarray] = {}
        punt_tbs: dict[int, np.ndarray] = {}
        tb_yl_set = set(gm_meta.get("punt_touchback_yardlines", []))
        for yl in gm_meta["punt_yardlines"]:
            yl_int = int(yl)
            punt_dists[yl_int] = np.asarray(npz[f"punt_dist_{yl_int}"], dtype=np.float64)
            if yl_int in tb_yl_set and f"punt_tb_{yl_int}" in npz:
                punt_tbs[yl_int] = np.asarray(npz[f"punt_tb_{yl_int}"], dtype=np.bool_)

    kicker_meta_df = pd.DataFrame(km_meta["kicker_meta_records"], columns=km_meta["kicker_meta_columns"])
    kick_model = HierarchicalKickModel(
        beta=kick_beta,
        theta=kick_theta,
        tau=float(km_meta["tau"]),
        cov_full=kick_cov_full,
        kicker_to_idx={str(k): int(v) for k, v in km_meta["kicker_to_idx"].items()},
        kicker_meta=kicker_meta_df,
        feature_names=list(km_meta["feature_names"]),
        train_metrics=km_meta["train_metrics"],
        validation_metrics=km_meta["validation_metrics"],
        calibration_bins=km_meta["calibration_bins"],
        selection_diagnostics=km_meta["selection_diagnostics"],
    )
    game_models = GameDecisionModels(
        wp_beta=wp_beta,
        wp_feature_names=list(gm_meta["wp_feature_names"]),
        wp_validation=gm_meta["wp_validation"],
        close_finish_beta=close_finish_beta,
        late_to_value_wp=float(gm_meta["late_to_value_wp"]),
        punt_distributions=punt_dists,
        punt_touchbacks=punt_tbs,
        conv_beta=conv_beta,
        conv_validation=gm_meta["conv_validation"],
    )
    return {"kick_model": kick_model, "game_models": game_models}


__all__ = [
    "MODEL_ARRAYS_FILENAME",
    "MODEL_ARTIFACT_VERSION",
    "MODEL_MANIFEST_FILENAME",
    "load_enriched_tables",
    "load_model_bundle",
    "load_wp_training_datasets",
    "save_model_bundle",
]
