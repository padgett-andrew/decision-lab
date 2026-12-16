"""Unit tests for the unified decision-lab CLI and study registry."""

from __future__ import annotations

from decision_lab.cli import build_parser, main
from decision_lab.studies import STUDIES


def test_cli_list_prints_registered_studies(capsys) -> None:
    main(["list"])
    out = capsys.readouterr().out
    assert "nfl" in out
    assert "Weather, Timeouts & NFL 4th-Down Decisions" in out
    assert len(STUDIES) >= 1


def test_cli_parses_nfl_export_default_path() -> None:
    parser = build_parser()
    args = parser.parse_args(["nfl", "export"])
    assert args.command == "nfl"
    assert args.nfl_cmd == "export"
    assert args.out.name == "decision-lab-nfl.json"
