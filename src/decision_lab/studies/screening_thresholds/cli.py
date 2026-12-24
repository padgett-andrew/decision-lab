"""CLI subcommands for Study 02 (`decision-lab screening ...`)."""

from __future__ import annotations

import argparse
from pathlib import Path

from decision_lab.config import DEFAULT_EXPORT_DIR
from decision_lab.studies.screening_thresholds.export import export_screening_bundle
from decision_lab.studies.screening_thresholds.presets import PRESETS


def register_subcommands(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the `screening` subcommand group on the root Decision Lab CLI."""
    sc_parser = subparsers.add_parser(
        "screening",
        help="Run Study 02: Bayesian screening, asymmetric costs, and correlated testing.",
    )
    sc_sub = sc_parser.add_subparsers(dest="screening_cmd", required=True)

    sc_sub.add_parser("presets", help="List all empirical benchmark presets.")
    p_exp = sc_sub.add_parser("export", help="Export compact JSON artifact (defaults to ./exports/).")
    p_exp.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "decision-lab-screening.json",
        help="Destination JSON path (default: ./exports/decision-lab-screening.json).",
    )
    p_exp.add_argument(
        "--summary",
        action="store_true",
        help="Print a human-readable preset summary table after exporting.",
    )
    sc_parser.set_defaults(handler=dispatch)


def dispatch(args: argparse.Namespace) -> None:
    """Execute the selected `decision-lab screening` action."""
    if args.screening_cmd == "presets":
        for preset in PRESETS:
            print(f"{preset.id:<18} p={preset.prevalence:.4f}  {preset.name}")
    elif args.screening_cmd == "export":
        export_screening_bundle(args.out)
        if args.summary:
            print(f"Exported Study 02 Screening bundle -> {args.out} ({len(PRESETS)} presets)")
            for preset in PRESETS:
                print(
                    f"  {preset.id:<18} p={preset.prevalence:>6.2%}  "
                    f"Se={preset.test1.sensitivity:.2f} Sp={preset.test1.specificity:.3f}  {preset.name}"
                )
