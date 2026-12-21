"""Deterministic JSON Schema exporter for Decision Lab web bundle contracts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from decision_lab.config import ROOT_DIR
from decision_lab.schemas.nfl_fourth_down import (
    NFL_SCHEMA_FILENAME,
    NFL_SCHEMA_ID,
    NFL_SCHEMA_VERSION,
    NflWebBundle,
)
from decision_lab.schemas.screening_thresholds import (
    SCREENING_SCHEMA_FILENAME,
    SCREENING_SCHEMA_ID,
    SCREENING_SCHEMA_VERSION,
    ScreeningWebBundle,
)
from decision_lab.schemas.spia_annuities import (
    SPIA_SCHEMA_FILENAME,
    SPIA_SCHEMA_ID,
    SPIA_SCHEMA_VERSION,
    SpiaWebBundle,
)

SCHEMAS_DIR = ROOT_DIR / "schemas"
JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"


@dataclass(frozen=True)
class SchemaContract:
    """Versioned JSON Schema contract metadata linking a study to its consumer schema."""

    study_slug: str
    filename: str
    schema_id: str
    version: str
    model: type[BaseModel]


SCHEMA_CONTRACTS: tuple[SchemaContract, ...] = (
    SchemaContract(
        study_slug="nfl_fourth_down",
        filename=NFL_SCHEMA_FILENAME,
        schema_id=NFL_SCHEMA_ID,
        version=NFL_SCHEMA_VERSION,
        model=NflWebBundle,
    ),
    SchemaContract(
        study_slug="screening_thresholds",
        filename=SCREENING_SCHEMA_FILENAME,
        schema_id=SCREENING_SCHEMA_ID,
        version=SCREENING_SCHEMA_VERSION,
        model=ScreeningWebBundle,
    ),
    SchemaContract(
        study_slug="spia_annuities",
        filename=SPIA_SCHEMA_FILENAME,
        schema_id=SPIA_SCHEMA_ID,
        version=SPIA_SCHEMA_VERSION,
        model=SpiaWebBundle,
    ),
)


def build_contract_json_schema(contract: SchemaContract) -> dict[str, Any]:
    """Generate a deterministic JSON Schema Draft 2020-12 document for a contract."""
    raw = contract.model.model_json_schema()
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": contract.schema_id,
        "x-schema-version": contract.version,
        "x-study-slug": contract.study_slug,
        **raw,
    }


def export_all_schemas(out_dir: Path | None = None) -> list[Path]:
    """Write all registered JSON Schema contract files deterministically."""
    target_dir = SCHEMAS_DIR if out_dir is None else out_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for contract in SCHEMA_CONTRACTS:
        schema_doc = build_contract_json_schema(contract)
        dest = target_dir / contract.filename
        dest.write_text(json.dumps(schema_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(dest)
    return written
