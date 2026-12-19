"""Offline JSON Schema & Pydantic contract tests for the Screening Thresholds web bundle."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from decision_lab.schemas import (
    SCHEMAS_DIR,
    SCREENING_SCHEMA_FILENAME,
    SCREENING_SCHEMA_VERSION,
    ScreeningWebBundle,
)
from decision_lab.studies.screening_thresholds import export_screening_bundle
from tests.studies.nfl_fourth_down.pbp_fixtures import reject_non_finite

SCHEMA_PATH = SCHEMAS_DIR / SCREENING_SCHEMA_FILENAME


def test_screening_web_bundle_conforms_to_versioned_json_schema_offline(tmp_path: Path) -> None:
    """Export deterministic Study 02 bundle and validate against committed JSON Schema."""
    assert SCHEMA_PATH.exists(), f"Missing committed JSON Schema contract at {SCHEMA_PATH}"
    schema_doc = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema_doc)
    validator = Draft202012Validator(schema_doc)

    out_path = tmp_path / "decision-lab-screening.json"
    export_screening_bundle(out_path, generated_utc="2026-12-19T00:00:00Z")
    assert out_path.stat().st_size < 51_200

    data = json.loads(out_path.read_text(encoding="utf-8"), parse_constant=reject_non_finite)
    assert data["meta"]["schema_version"] == SCREENING_SCHEMA_VERSION
    assert data["meta"]["generated_utc"] == "2026-12-19T00:00:00Z"

    parsed = ScreeningWebBundle.model_validate(data)
    validator.validate(data)
    assert len(parsed.presets) == 7

    # Tightened schema rejects unknown citation references and mismatched series lengths
    bad_cit = json.loads(out_path.read_text(encoding="utf-8"))
    bad_cit["presets"][0]["citation_ids"].append("nonexistent_citation")
    with pytest.raises(ValueError, match="Unknown citation IDs"):
        ScreeningWebBundle.model_validate(bad_cit)

    bad_len = json.loads(out_path.read_text(encoding="utf-8"))
    bad_len["rho_attenuation"]["by_preset"]["psa_screening"]["ppv"].pop()
    with pytest.raises(ValueError, match="column lengths mismatch"):
        ScreeningWebBundle.model_validate(bad_len)
