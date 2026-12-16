"""Orchestrate fitting and persisting all Decision Lab (NFL 4th-Down Study) models."""

from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

from decision_lab.studies.nfl_fourth_down.config import ARTIFACTS_DIR, PROCESSED_DIR, ensure_dirs
from decision_lab.studies.nfl_fourth_down.models.kicking import fit_hierarchical_kick_model
from decision_lab.studies.nfl_fourth_down.models.win_prob import fit_game_decision_models


def run_all_models() -> Path:
    ensure_dirs()
    kicks_path = PROCESSED_DIR / "kicks_enriched.parquet"
    fd_path = PROCESSED_DIR / "fourth_downs.parquet"
    if not kicks_path.exists():
        raise FileNotFoundError(
            f"{kicks_path} missing. Run `decision-lab nfl ingest && decision-lab nfl enrich-metar` first."
        )

    kicks = pd.read_parquet(kicks_path)
    fourth_downs = pd.read_parquet(fd_path)

    print("Fitting Hierarchical Bayesian kick-make model (Empirical Bayes + Laplace)...")
    kick_model = fit_hierarchical_kick_model(kicks, fourth_downs)
    print("  Kick train metrics:", kick_model.train_metrics)
    print("  Kick 2024-2026 walk-forward validation:", kick_model.validation_metrics)

    print("Fitting outcome-calibrated Win Probability, Timeout Value, Punt, and 4th-Down models...")
    game_models = fit_game_decision_models(fourth_downs)
    print("  WP 2024-2026 walk-forward validation:", game_models.wp_validation)
    print("  4th-down conv 2024-2026 walk-forward validation:", game_models.conv_validation)

    out_path = ARTIFACTS_DIR / "models.pkl"
    with out_path.open("wb") as f:
        pickle.dump({"kick_model": kick_model, "game_models": game_models}, f)
    print(f"Saved fitted model bundle -> {out_path}")
    return out_path
