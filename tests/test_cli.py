"""Unit tests for the unified decision-lab CLI and study registry."""

from __future__ import annotations

from decision_lab.cli import build_parser, main
from decision_lab.studies import STUDIES


def test_cli_list_prints_registered_studies(capsys) -> None:
    main(["list"])
    out = capsys.readouterr().out
    assert "nfl" in out
    assert "Weather, Timeouts & NFL 4th-Down Decisions" in out
    assert "screening" in out
    assert "Why More Tests Is Bad, Actually" in out
    assert len(STUDIES) >= 2


def test_cli_parses_nfl_export_default_path() -> None:
    parser = build_parser()
    args = parser.parse_args(["nfl", "export"])
    assert args.command == "nfl"
    assert args.nfl_cmd == "export"
    assert args.out.name == "decision-lab-nfl.json"


def test_cli_screening_export_and_presets(tmp_path, capsys) -> None:
    parser = build_parser()
    args = parser.parse_args(["screening", "export"])
    assert args.command == "screening"
    assert args.screening_cmd == "export"
    assert args.out.name == "decision-lab-screening.json"

    main(["screening", "presets"])
    presets_out = capsys.readouterr().out
    assert "whole_body_mri" in presets_out
    assert "rare_disease" in presets_out
    assert "ai_escalation" in presets_out

    out_file = tmp_path / "screening.json"
    main(["screening", "export", "--out", str(out_file)])
    assert out_file.exists()
    assert out_file.stat().st_size < 51_200


def test_cli_export_schemas_writes_versioned_contracts(tmp_path, capsys) -> None:
    main(["export-schemas", "--out-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "nfl-fourth-down.v1.schema.json" in out
    assert "screening-thresholds.v1.schema.json" in out
    assert (tmp_path / "nfl-fourth-down.v1.schema.json").is_file()
    assert (tmp_path / "screening-thresholds.v1.schema.json").is_file()
