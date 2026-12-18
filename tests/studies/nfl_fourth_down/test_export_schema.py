"""Offline JSON Schema & Pydantic contract tests for the NFL 4th-down web bundle.

Never skips in CI: validates a deterministic synthetic export against both
`NflWebBundle` (Pydantic v2) and `schemas/nfl-fourth-down.v1.schema.json`.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from decision_lab.schemas import NFL_SCHEMA_FILENAME, NFL_SCHEMA_VERSION, SCHEMAS_DIR, NflWebBundle
from decision_lab.studies.nfl_fourth_down.export import web_bundle
from decision_lab.studies.nfl_fourth_down.export.web_bundle import export_web_bundle
from tests.studies.nfl_fourth_down.fixtures import (
    make_synthetic_kicks_and_fourth_downs,
    make_synthetic_models,
)

SCHEMA_PATH = SCHEMAS_DIR / NFL_SCHEMA_FILENAME


def _reject_non_finite(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant encountered: {token}")


def test_nfl_web_bundle_conforms_to_versioned_json_schema_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Export a deterministic synthetic NFL bundle and validate against the committed JSON Schema."""
    assert SCHEMA_PATH.exists(), f"Missing committed JSON Schema contract at {SCHEMA_PATH}"
    schema_doc = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema_doc)
    validator = Draft202012Validator(schema_doc)

    kick_model, game_models = make_synthetic_models()
    kicks, fourth_downs = make_synthetic_kicks_and_fourth_downs()

    artifacts_dir = tmp_path / "artifacts"
    processed_dir = tmp_path / "processed"
    artifacts_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)

    with (artifacts_dir / "models.pkl").open("wb") as f:
        pickle.dump({"kick_model": kick_model, "game_models": game_models}, f)
    kicks.to_parquet(processed_dir / "kicks_enriched.parquet", index=False)
    fourth_downs.to_parquet(processed_dir / "fourth_downs.parquet", index=False)

    monkeypatch.setattr(web_bundle, "ARTIFACTS_DIR", artifacts_dir)
    monkeypatch.setattr(web_bundle, "PROCESSED_DIR", processed_dir)

    out_path = tmp_path / "decision-lab-nfl.json"
    export_web_bundle(out_path)
    assert out_path.stat().st_size < 250_000

    data = json.loads(out_path.read_text(encoding="utf-8"), parse_constant=_reject_non_finite)
    assert data["meta"]["schema_version"] == NFL_SCHEMA_VERSION

    # Validate via both Pydantic v2 and JSON Schema Draft 2020-12
    parsed = NflWebBundle.model_validate(data)
    validator.validate(data)

    assert parsed.flagship.game_id == "2026_14_BUF_GB"
    assert len(parsed.interactive.kick_beta) == 10
    assert len(parsed.interactive.kick_cov_fixed) == 10
    assert len(parsed.interactive.wp_beta) == 13
    assert len(parsed.interactive.conv_beta) == 5
    assert len(parsed.season_2026_explorer) >= 10
