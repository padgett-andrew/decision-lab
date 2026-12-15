"""CLI entrypoint for Sports Decision Lab."""

from __future__ import annotations

import argparse
from pathlib import Path

from sports_decision_lab.ingest.metar import enrich_kicks_with_metar
from sports_decision_lab.ingest.nflverse import build_base_tables


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="sports-lab",
        description="Weather-adjusted NFL 4th-down & kicking decision science pipeline.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ingest", help="Download nflverse PBP (2016-2026) and build base tables.")
    p_metar = sub.add_parser("enrich-metar", help="Enrich kicks with IEM hourly ASOS/METAR physics.")
    p_metar.add_argument("--force", action="store_true", help="Re-download METAR station archives.")
    sub.add_parser("fit", help="Fit Hierarchical Bayesian kick, WP, and timeout models.")
    p_exp = sub.add_parser("export", help="Export compact JSON artifact for apadgett-com.")
    p_exp.add_argument(
        "--out",
        type=Path,
        default=Path("../apadgett-com/src/data/sports-decision-lab.json"),
        help="Destination JSON path.",
    )

    args = parser.parse_args()
    if args.cmd == "ingest":
        build_base_tables()
    elif args.cmd == "enrich-metar":
        enrich_kicks_with_metar(force_fetch=args.force)
    elif args.cmd == "fit":
        from sports_decision_lab.models.pipeline import run_all_models

        run_all_models()
    elif args.cmd == "export":
        from sports_decision_lab.export.web_bundle import export_web_bundle

        export_web_bundle(args.out)


if __name__ == "__main__":
    main()
