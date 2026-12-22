"""Unit tests for the unified decision-lab CLI, study paths config, NFL CLI dispatch, and check_file_sizes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from decision_lab.cli import build_parser, main
from decision_lab.config import (
    DEFAULT_EXPORT_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    REFERENCE_DIR,
    get_study_paths,
)
from decision_lab.studies import STUDIES
from decision_lab.studies.nfl_fourth_down import cli as nfl_cli
from scripts import check_file_sizes


def test_cli_list_prints_registered_studies(capsys: pytest.CaptureFixture[str]) -> None:
    main(["list"])
    out = capsys.readouterr().out
    assert "nfl" in out
    assert "Weather, Timeouts & NFL 4th-Down Decisions" in out
    assert "screening" in out
    assert "Why More Tests Is Bad, Actually" in out
    assert "spia" in out
    assert "Why Almost Nobody Buys Annuities" in out
    assert len(STUDIES) >= 3


def test_cli_parses_nfl_export_default_path() -> None:
    parser = build_parser()
    args = parser.parse_args(["nfl", "export"])
    assert args.command == "nfl"
    assert args.nfl_cmd == "export"
    assert args.out == DEFAULT_EXPORT_DIR / "decision-lab-nfl.json"


def test_cli_screening_export_and_presets(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    args = parser.parse_args(["screening", "export"])
    assert args.command == "screening"
    assert args.screening_cmd == "export"
    assert args.out == DEFAULT_EXPORT_DIR / "decision-lab-screening.json"

    main(["screening", "presets"])
    presets_out = capsys.readouterr().out
    assert "whole_body_mri" in presets_out
    assert "rare_disease" in presets_out
    assert "ai_escalation" in presets_out

    out_file = tmp_path / "screening.json"
    main(["screening", "export", "--out", str(out_file)])
    assert out_file.exists()
    assert out_file.stat().st_size < 51_200


def test_cli_spia_export_and_presets(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    args = parser.parse_args(["spia", "export"])
    assert args.command == "spia"
    assert args.spia_cmd == "export"
    assert args.out == DEFAULT_EXPORT_DIR / "decision-lab-spia.json"

    main(["spia", "presets"])
    presets_out = capsys.readouterr().out
    assert "healthy_retiree_65" in presets_out
    assert "early_retiree_50" in presets_out
    assert "social_security_bridge" in presets_out
    assert "bequest_and_liquidity" in presets_out

    out_file = tmp_path / "spia.json"
    main(["spia", "export", "--out", str(out_file)])
    assert out_file.exists()
    assert out_file.stat().st_size < 77_824


def test_cli_export_schemas_writes_versioned_contracts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["export-schemas", "--out-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "nfl-fourth-down.v1.schema.json" in out
    assert "screening-thresholds.v1.schema.json" in out
    assert "spia-annuities.v1.schema.json" in out
    assert (tmp_path / "nfl-fourth-down.v1.schema.json").is_file()
    assert (tmp_path / "screening-thresholds.v1.schema.json").is_file()
    assert (tmp_path / "spia-annuities.v1.schema.json").is_file()


def test_get_study_paths_defaults_overrides_and_ensure_dirs(tmp_path: Path) -> None:
    default_paths = get_study_paths("grid_storage")
    assert default_paths.raw_dir == RAW_DIR / "grid_storage"
    assert default_paths.processed_dir == PROCESSED_DIR / "grid_storage"
    assert default_paths.reference_dir == REFERENCE_DIR / "grid_storage"
    assert default_paths.artifacts_dir == PROCESSED_DIR / "grid_storage" / "artifacts"

    custom = get_study_paths(
        "demo",
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "proc",
        reference_dir=tmp_path / "ref",
        artifacts_dir=tmp_path / "art",
    )
    custom.ensure_dirs()
    assert custom.raw_dir.is_dir()
    assert custom.processed_dir.is_dir()
    assert custom.artifacts_dir.is_dir()
    assert not custom.reference_dir.exists()


def test_nfl_cli_dispatch_and_run_fit_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[str, Any]] = []
    monkeypatch.setattr(nfl_cli, "build_base_tables", lambda: calls.append(("ingest", None)))
    monkeypatch.setattr(
        nfl_cli, "enrich_kicks_with_metar", lambda *, force_fetch: calls.append(("metar", force_fetch))
    )
    monkeypatch.setattr(nfl_cli, "export_web_bundle", lambda out: calls.append(("export", out)))

    class _FakeModel:
        train_metrics = {"n_kicks": 10}
        validation_metrics = {"brier_full": 0.14}
        wp_validation = {"brier_model": 0.15}
        conv_validation = {"brier_full": 0.21}

    monkeypatch.setattr(nfl_cli, "load_enriched_tables", lambda: ("kicks_df", "fd_df"))
    monkeypatch.setattr(nfl_cli, "load_wp_training_datasets", lambda: ("wp_df", "cf_df", "late_df"))
    monkeypatch.setattr(
        nfl_cli,
        "fit_all_models",
        lambda *_args: {"kick_model": _FakeModel(), "game_models": _FakeModel()},
    )
    saved_path = tmp_path / "models.json"
    monkeypatch.setattr(nfl_cli, "save_model_bundle", lambda _b: saved_path)

    main(["nfl", "ingest"])
    main(["nfl", "enrich-metar", "--force"])
    main(["nfl", "fit"])
    out_json = tmp_path / "out.json"
    main(["nfl", "export", "--out", str(out_json)])

    assert calls == [("ingest", None), ("metar", True), ("export", out_json)]
    fit_stdout = capsys.readouterr().out
    assert "Saved fitted model bundle" in fit_stdout


def test_check_file_sizes_pass_warn_fail_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    (ok_dir / "small.py").write_text("x = 1\n" * 10, encoding="utf-8")
    assert check_file_sizes.count_lines(ok_dir / "small.py") == 10
    assert check_file_sizes.main(["--root", str(ok_dir)]) == 0

    warn_dir = tmp_path / "warn"
    warn_dir.mkdir()
    (warn_dir / "medium.py").write_text("x = 1\n" * 405, encoding="utf-8")
    assert check_file_sizes.main([str(warn_dir)]) == 0
    assert "WARN" in capsys.readouterr().out

    fail_dir = tmp_path / "fail"
    fail_dir.mkdir()
    (fail_dir / "huge.py").write_text("x = 1\n" * 505, encoding="utf-8")
    assert check_file_sizes.check_directory(fail_dir) == 1
    assert "FAIL" in capsys.readouterr().out

    assert check_file_sizes.check_directory(tmp_path / "missing") == 1
    assert check_file_sizes.check_directory(ok_dir / "small.py") == 1

    with pytest.raises(SystemExit):
        check_file_sizes.parse_args(["--root", str(ok_dir), str(ok_dir)])
