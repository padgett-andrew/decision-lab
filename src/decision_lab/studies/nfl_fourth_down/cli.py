"""CLI subcommands for the NFL 4th-Down & Kicking study (`decision-lab nfl ...`)."""

from __future__ import annotations

import argparse
from pathlib import Path

from decision_lab.config import DEFAULT_EXPORT_DIR
from decision_lab.studies.nfl_fourth_down.export.web_bundle import export_web_bundle
from decision_lab.studies.nfl_fourth_down.ingest.datasets import (
    load_enriched_tables,
    load_wp_training_datasets,
    save_model_bundle,
)
from decision_lab.studies.nfl_fourth_down.ingest.metar import enrich_kicks_with_metar
from decision_lab.studies.nfl_fourth_down.ingest.nflverse import build_base_tables
from decision_lab.studies.nfl_fourth_down.models.pipeline import fit_all_models


def run_fit_pipeline() -> Path:
    """Load cached parquet tables, fit pure statistical models, and persist versioned JSON+NPZ artifacts."""
    kicks, fourth_downs = load_enriched_tables()
    wp_plays, close_finish_plays, late_q4_plays = load_wp_training_datasets()

    print("Fitting Hierarchical Bayesian kick-make, WP, Timeout, Punt, and 4th-Down models...")
    bundle = fit_all_models(kicks, fourth_downs, wp_plays, close_finish_plays, late_q4_plays)
    kick_model = bundle["kick_model"]
    game_models = bundle["game_models"]

    print("  Kick train metrics:", kick_model.train_metrics)
    print("  Kick 2024-2026 walk-forward validation:", kick_model.validation_metrics)
    print("  WP 2024-2026 walk-forward validation:", game_models.wp_validation)
    print("  4th-down conv 2024-2026 walk-forward validation:", game_models.conv_validation)

    out_path = save_model_bundle(bundle)
    print(f"Saved fitted model bundle -> {out_path}")
    return out_path


def register_subcommands(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the `nfl` subcommand group on the root Decision Lab CLI."""
    nfl_parser = subparsers.add_parser(
        "nfl",
        help="Run the weather-adjusted NFL 4th-down & kicking decision study.",
    )
    nfl_sub = nfl_parser.add_subparsers(dest="nfl_cmd", required=True)

    nfl_sub.add_parser("ingest", help="Download nflverse PBP (2016-2026) and build base tables.")
    p_metar = nfl_sub.add_parser("enrich-metar", help="Enrich kicks with IEM hourly ASOS/METAR physics.")
    p_metar.add_argument("--force", action="store_true", help="Re-download METAR station archives.")
    nfl_sub.add_parser("fit", help="Fit Hierarchical Bayesian kick, WP, and timeout models.")
    p_exp = nfl_sub.add_parser("export", help="Export compact JSON artifact (defaults to ./exports/).")
    p_exp.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "decision-lab-nfl.json",
        help="Destination JSON path (default: ./exports/decision-lab-nfl.json).",
    )
    nfl_parser.set_defaults(handler=dispatch)


def dispatch(args: argparse.Namespace) -> None:
    """Execute the selected `decision-lab nfl` action."""
    if args.nfl_cmd == "ingest":
        build_base_tables()
    elif args.nfl_cmd == "enrich-metar":
        enrich_kicks_with_metar(force_fetch=args.force)
    elif args.nfl_cmd == "fit":
        run_fit_pipeline()
    elif args.nfl_cmd == "export":
        export_web_bundle(args.out)
