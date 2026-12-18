"""CLI subcommands for the NFL 4th-Down & Kicking study (`decision-lab nfl ...`)."""

from __future__ import annotations

import argparse
from pathlib import Path

from decision_lab.config import DEFAULT_WEB_DATA_DIR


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
    p_exp = nfl_sub.add_parser("export", help="Export compact JSON artifact for apadgett-com.")
    p_exp.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_WEB_DATA_DIR / "decision-lab-nfl.json",
        help="Destination JSON path.",
    )
    nfl_parser.set_defaults(handler=dispatch)


def dispatch(args: argparse.Namespace) -> None:
    """Execute the selected `decision-lab nfl` action."""
    if args.nfl_cmd == "ingest":
        from decision_lab.studies.nfl_fourth_down.ingest.nflverse import build_base_tables

        build_base_tables()
    elif args.nfl_cmd == "enrich-metar":
        from decision_lab.studies.nfl_fourth_down.ingest.metar import enrich_kicks_with_metar

        enrich_kicks_with_metar(force_fetch=args.force)
    elif args.nfl_cmd == "fit":
        from decision_lab.studies.nfl_fourth_down.models.pipeline import run_all_models

        run_all_models()
    elif args.nfl_cmd == "export":
        from decision_lab.studies.nfl_fourth_down.export.web_bundle import export_web_bundle

        export_web_bundle(args.out)
