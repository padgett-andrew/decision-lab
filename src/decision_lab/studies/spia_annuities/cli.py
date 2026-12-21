"""CLI subcommands for Study 03 (`decision-lab spia ...`)."""

from __future__ import annotations

import argparse
from pathlib import Path

from decision_lab.config import DEFAULT_EXPORT_DIR
from decision_lab.studies.spia_annuities.export import export_spia_bundle
from decision_lab.studies.spia_annuities.presets import PRESETS


def register_subcommands(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the `spia` subcommand group on the root Decision Lab CLI."""
    spia_parser = subparsers.add_parser(
        "spia",
        help="Run Study 03: SPIAs, mortality credits, adverse selection, and the Annuity Puzzle.",
    )
    spia_sub = spia_parser.add_subparsers(dest="spia_cmd", required=True)

    spia_sub.add_parser("presets", help="List all canonical annuity benchmark presets.")
    p_exp = spia_sub.add_parser("export", help="Export compact JSON artifact (defaults to ./exports/).")
    p_exp.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "decision-lab-spia.json",
        help="Destination JSON path (default: ./exports/decision-lab-spia.json).",
    )
    spia_parser.set_defaults(handler=dispatch)


def dispatch(args: argparse.Namespace) -> None:
    """Execute the selected `decision-lab spia` action."""
    if args.spia_cmd == "presets":
        for preset in PRESETS:
            p = preset.parameters
            print(f"{preset.id:<22} age={p.purchase_age} h={p.health_multiplier:.2f}  {preset.name}")
    elif args.spia_cmd == "export":
        export_spia_bundle(args.out)
