"""Offline JSON Schema & Pydantic contract tests for the Screening Thresholds web bundle."""

from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from decision_lab.schemas import (
    SCHEMAS_DIR,
    SCREENING_SCHEMA_FILENAME,
    SCREENING_SCHEMA_VERSION,
    ScreeningWebBundle,
)
from decision_lab.studies.screening_thresholds import export_screening_bundle

SCHEMA_PATH = SCHEMAS_DIR / SCREENING_SCHEMA_FILENAME


def _reject_non_finite(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant encountered: {token}")


def test_screening_web_bundle_conforms_to_versioned_json_schema_offline(tmp_path: Path) -> None:
    """Export deterministic Study 02 bundle and validate against committed JSON Schema."""
    assert SCHEMA_PATH.exists(), f"Missing committed JSON Schema contract at {SCHEMA_PATH}"
    schema_doc = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema_doc)
    validator = Draft202012Validator(schema_doc)

    out_path = tmp_path / "decision-lab-screening.json"
    export_screening_bundle(out_path)
    assert out_path.stat().st_size < 51_200

    data = json.loads(out_path.read_text(encoding="utf-8"), parse_constant=_reject_non_finite)
    assert data["meta"]["schema_version"] == SCREENING_SCHEMA_VERSION

    parsed = ScreeningWebBundle.model_validate(data)
    validator.validate(data)
    assert len(parsed.presets) == 7
