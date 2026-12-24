"""Executable architectural invariant tests: pure-model I/O isolation, study layout, zero skips, schema drift."""

from __future__ import annotations

import ast
import json
import tomllib
from pathlib import Path

from jsonschema import Draft202012Validator

from decision_lab.config import ROOT_DIR
from decision_lab.schemas import JSON_SCHEMA_DRAFT, SCHEMA_CONTRACTS, SCHEMAS_DIR, build_contract_json_schema
from decision_lab.studies import PYTHON_STUDIES, STUDIES

SRC_ROOT = ROOT_DIR / "src" / "decision_lab"
TESTS_ROOT = ROOT_DIR / "tests"
PYPROJECT_PATH = ROOT_DIR / "pyproject.toml"

FORBIDDEN_PURE_IMPORTS = frozenset({"duckdb", "httpx", "urllib", "pyarrow", "pickle", "requests"})
FORBIDDEN_PURE_ATTR_CALLS = frozenset(
    {
        "open",
        "read_text",
        "write_text",
        "read_bytes",
        "write_bytes",
        "read_parquet",
        "to_parquet",
        "read_csv",
        "to_csv",
        "read_json",
        "to_json",
        "urlopen",
        "urlretrieve",
    }
)
FORBIDDEN_PURE_BUILTIN_CALLS = frozenset({"open"})
NON_PURE_STUDY_FILES = frozenset({"__init__.py", "cli.py", "config.py", "export.py", "presets.py", "citations.py"})
NON_PURE_STUDY_DIRS = frozenset({"ingest", "export"})


def _pure_model_files() -> list[Path]:
    """Collect core modules and every pure study computation module (including future sibling modules)."""
    files = list((SRC_ROOT / "core").rglob("*.py"))
    for study in PYTHON_STUDIES:
        study_dir = SRC_ROOT / "studies" / study.slug
        for path in study_dir.rglob("*.py"):
            rel_parts = path.relative_to(study_dir).parts
            if rel_parts[0] in NON_PURE_STUDY_DIRS:
                continue
            if len(rel_parts) == 1 and rel_parts[0] in NON_PURE_STUDY_FILES:
                continue
            files.append(path)
    return sorted(set(files))


def test_pure_core_and_study_models_contain_zero_io_or_network_calls() -> None:
    """Core and study models must never import network/DB/pickle libs or invoke disk parquet/file I/O."""
    pure_files = _pure_model_files()
    assert len(pure_files) >= 10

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
    """Every Python study must have tests/studies/<slug>/ and schema; Rust SPIA study must be registered."""
    contract_slugs = {c.study_slug for c in SCHEMA_CONTRACTS}
    for study in PYTHON_STUDIES:
        study_tests = TESTS_ROOT / "studies" / study.slug
        assert study_tests.is_dir(), f"Missing standardized test dir: {study_tests}"
        assert any(study_tests.glob("test_*.py")), f"No test_*.py files in {study_tests}"
        assert study.slug in contract_slugs, f"Study `{study.slug}` missing from SCHEMA_CONTRACTS"

    rust_slugs = {s.slug for s in STUDIES if s.engine == "rust/wasm"}
    assert "spia_annuities" in rust_slugs


def test_importlinter_covers_every_registered_study() -> None:
    """Every Python study must appear in [tool.importlinter] independence and forbidden contracts."""
    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    contracts = pyproject["tool"]["importlinter"]["contracts"]

    indep_modules: set[str] = set()
    forbidden_sources: set[str] = set()
    for contract in contracts:
        if contract.get("type") == "independence":
            indep_modules.update(contract.get("modules", []))
        elif contract.get("type") == "forbidden":
            forbidden_sources.update(contract.get("source_modules", []))

    for study in PYTHON_STUDIES:
        study_pkg = f"decision_lab.studies.{study.slug}"
        assert study_pkg in indep_modules, f"{study_pkg} missing from [tool.importlinter] independence contract"
        expected_models = f"{study_pkg}.models"
        assert expected_models in forbidden_sources, (
            f"{expected_models} missing from [tool.importlinter] pure-model forbidden contract"
        )


def test_zero_pytest_skip_in_test_suite() -> None:
    """Tests must remain 100% offline and deterministic with zero `pytest.skip()` or `@pytest.mark.skip`."""
    violations: list[str] = []
    for path in sorted(TESTS_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(ROOT_DIR)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr in {"skip", "skipif"}:
                    violations.append(f"{rel}:{node.lineno} forbidden `.{func.attr}()` call")
            elif (
                isinstance(node, ast.Attribute)
                and node.attr in {"skip", "skipif"}
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "mark"
            ):
                violations.append(f"{rel}:{node.lineno} forbidden `@pytest.mark.{node.attr}`")

    assert not violations, "Skipped tests violate offline CI invariant:\n" + "\n".join(violations)


def test_committed_json_schemas_match_pydantic_models_without_drift() -> None:
    """Committed `schemas/*.schema.json` files for Python studies must match Pydantic v2 output."""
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


def test_rust_owned_spia_schema_exists_and_is_valid_draft_2020_12() -> None:
    """Rust-owned `schemas/spia-annuities.v1.schema.json` must remain committed and valid Draft 2020-12."""
    schema_path = SCHEMAS_DIR / "spia-annuities.v1.schema.json"
    assert schema_path.is_file(), (
        f"Missing {schema_path}. Run `make export-schemas` (decision-engine-cli) to generate."
    )
    doc = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(doc)
    assert doc["$schema"] == JSON_SCHEMA_DRAFT
    assert doc["$id"] == "https://apadgett.com/schemas/decision-lab/spia-annuities.v1.schema.json"
    assert doc["x-schema-version"] == "1.0.0"
    assert doc["x-study-slug"] == "spia_annuities"


def test_study_tests_have_zero_cross_study_imports() -> None:
    """Study test directories must remain independent and import shared helpers from `tests.helpers`."""
    study_slugs = {s.slug for s in STUDIES}
    violations: list[str] = []
    for slug in sorted(study_slugs):
        other_slugs = study_slugs - {slug}
        study_test_dir = TESTS_ROOT / "studies" / slug
        for path in sorted(study_test_dir.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            rel = path.relative_to(ROOT_DIR)
            for node in ast.walk(tree):
                imported: list[str] = []
                if isinstance(node, ast.Import):
                    imported = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported = [node.module]
                for mod in imported:
                    for other in other_slugs:
                        if f"studies.{other}" in mod:
                            violations.append(f"{rel}:{node.lineno} cross-study test import `{mod}`")
    assert not violations, "Cross-study test imports found:\n" + "\n".join(violations)
