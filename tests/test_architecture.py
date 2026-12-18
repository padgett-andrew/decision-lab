"""Executable architectural invariant tests: pure-model I/O isolation, study layout, and schema drift."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from decision_lab.config import ROOT_DIR
from decision_lab.schemas import SCHEMA_CONTRACTS, SCHEMAS_DIR, build_contract_json_schema
from decision_lab.studies import STUDIES

SRC_ROOT = ROOT_DIR / "src" / "decision_lab"
TESTS_ROOT = ROOT_DIR / "tests"

FORBIDDEN_PURE_IMPORTS = frozenset({"duckdb", "httpx", "urllib", "pyarrow", "pickle", "requests"})
FORBIDDEN_PURE_ATTR_CALLS = frozenset(
    {"read_parquet", "to_parquet", "read_csv", "to_csv", "read_json", "to_json", "urlopen", "urlretrieve"}
)
FORBIDDEN_PURE_BUILTIN_CALLS = frozenset({"open"})


def _pure_model_files() -> list[Path]:
    files = list((SRC_ROOT / "core").rglob("*.py"))
    for study in STUDIES:
        study_dir = SRC_ROOT / "studies" / study.slug
        models_dir = study_dir / "models"
        if models_dir.is_dir():
            files.extend(models_dir.rglob("*.py"))
        models_file = study_dir / "models.py"
        if models_file.is_file():
            files.append(models_file)
        cal_file = study_dir / "calibration.py"
        if cal_file.is_file():
            files.append(cal_file)
    return sorted(files)


def test_pure_core_and_study_models_contain_zero_io_or_network_calls() -> None:
    """Core and study models must never import network/DB/pickle libs or invoke disk parquet/file I/O."""
    pure_files = _pure_model_files()
    assert len(pure_files) >= 8

    violations: list[str] = []
    for path in pure_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(ROOT_DIR)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_PURE_IMPORTS:
                        violations.append(f"{rel}:{node.lineno} forbidden import `{alias.name}`")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_PURE_IMPORTS:
                    violations.append(f"{rel}:{node.lineno} forbidden import from `{node.module}`")
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr in FORBIDDEN_PURE_ATTR_CALLS:
                    violations.append(f"{rel}:{node.lineno} forbidden I/O call `.{func.attr}()`")
                elif isinstance(func, ast.Name) and func.id in FORBIDDEN_PURE_BUILTIN_CALLS:
                    violations.append(f"{rel}:{node.lineno} forbidden builtin I/O call `{func.id}()`")

    assert not violations, "Pure-model I/O violations found:\n" + "\n".join(violations)


def test_every_registered_study_has_standardized_test_directory_and_schema_contract() -> None:
    """Every study in STUDIES must have tests/studies/<slug>/ and a versioned JSON Schema contract."""
    contract_slugs = {c.study_slug for c in SCHEMA_CONTRACTS}
    for study in STUDIES:
        study_tests = TESTS_ROOT / "studies" / study.slug
        assert study_tests.is_dir(), f"Missing standardized test dir: {study_tests}"
        assert any(study_tests.glob("test_*.py")), f"No test_*.py files in {study_tests}"
        assert study.slug in contract_slugs, f"Study `{study.slug}` missing from SCHEMA_CONTRACTS"


def test_committed_json_schemas_match_pydantic_models_without_drift() -> None:
    """Committed `schemas/*.schema.json` files must exactly match Pydantic v2 model_json_schema()."""
    for contract in SCHEMA_CONTRACTS:
        schema_path = SCHEMAS_DIR / contract.filename
        assert schema_path.is_file(), (
            f"Missing {schema_path}. Run `uv run decision-lab export-schemas` to generate."
        )
        committed = json.loads(schema_path.read_text(encoding="utf-8"))
        expected = build_contract_json_schema(contract)
        assert committed == expected, (
            f"Schema drift in {schema_path.relative_to(ROOT_DIR)}. "
            "Run `make export-schemas` and commit the updated schema."
        )
