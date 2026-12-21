"""Unified CLI entrypoint for Decision Lab."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from decision_lab.schemas import SCHEMAS_DIR, export_all_schemas
from decision_lab.studies import STUDIES
from decision_lab.studies.nfl_fourth_down.cli import register_subcommands as register_nfl
from decision_lab.studies.screening_thresholds.cli import (
    register_subcommands as register_screening,
)
from decision_lab.studies.spia_annuities.cli import register_subcommands as register_spia


def _cmd_list(_args: argparse.Namespace) -> None:
    for study in STUDIES:
        print(f"{study.cli_name:<12} [{study.status}] {study.title} ({study.domain})")
        print(f"             {study.summary}")


def _cmd_export_schemas(args: argparse.Namespace) -> None:
    written = export_all_schemas(args.out_dir)
    for path in written:
        print(f"Exported JSON Schema -> {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="decision-lab",
        description="Quantitative decision-making and policy analysis lab.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List registered decision and policy studies.")
    p_list.set_defaults(handler=_cmd_list)

    p_schemas = sub.add_parser(
        "export-schemas",
        help="Export versioned JSON Schema contracts for web bundle consumers.",
    )
    p_schemas.add_argument(
        "--out-dir",
        type=Path,
        default=SCHEMAS_DIR,
        help="Destination directory for *.schema.json files.",
    )
    p_schemas.set_defaults(handler=_cmd_export_schemas)

    register_nfl(sub)
    register_screening(sub)
    register_spia(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
