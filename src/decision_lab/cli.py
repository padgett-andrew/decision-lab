"""Unified CLI entrypoint for Decision Lab."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from decision_lab.studies import STUDIES
from decision_lab.studies.nfl_fourth_down.cli import register_subcommands as register_nfl
from decision_lab.studies.screening_thresholds.cli import (
    register_subcommands as register_screening,
)


def _cmd_list(_args: argparse.Namespace) -> None:
    for study in STUDIES:
        print(f"{study.cli_name:<12} [{study.status}] {study.title} ({study.domain})")
        print(f"             {study.summary}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="decision-lab",
        description="Quantitative decision-making and policy analysis lab.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List registered decision and policy studies.")
    p_list.set_defaults(handler=_cmd_list)

    register_nfl(sub)
    register_screening(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
