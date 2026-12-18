---
name: add-study
description: Add a new self-contained quantitative decision or policy study to Decision Lab with pure models, import-linter isolation, versioned JSON Schema contract, CLI wiring, and offline CI tests.
---

# Skill: Add a Decision Lab Study

Follow these steps in order when adding a new study `<slug>` (snake_case, e.g., `grid_storage_sizing`):

## 1. Scaffold Study Modules (`src/decision_lab/studies/<slug>/`)
- Create `src/decision_lab/studies/<slug>/` with clean layer separation:
  - `config.py`: use `get_study_paths("<slug>")` from `decision_lab.config`.
  - `models/` (or `models.py`): **100% pure** estimation, simulation, and decision math (zero `duckdb`, `urllib`, `httpx`, `pyarrow`, `pickle`, `read_parquet`, or `open`). Reuse `decision_lab.core.evaluation` (`summarize_draws`, `expected_value_comparison`, `breakeven_probability`, `brier_score`, `log_loss`).
  - `ingest/` (optional): external fetches (`https://` validated), parameterized DuckDB `read_parquet($1)`, and local cache I/O.
  - `export/` (or `export.py`): builds compact, finite JSON bundle with `meta.schema_version = "1.0.0"` and validates via Pydantic before writing.
  - `cli.py`: exposes `register_subcommands(subparsers)` with top-level imports.
- Keep every file `<= 400` lines (hard ceiling `500`), functions `<= 50` statements, cyclomatic complexity `<= 12`, and `<= 6` parameters (use frozen dataclasses for structured inputs).

## 2. Register Study & CLI
1. Add a `StudySpec` entry to `STUDIES` in `src/decision_lab/studies/__init__.py`.
2. Wire `register_subcommands` in `src/decision_lab/cli.py`.
3. Add convenient targets in `Makefile` (e.g., `<cli_name>-export`).

## 3. Add Mechanical Import Boundaries (`pyproject.toml`)
1. Add `"decision_lab.studies.<slug>"` to the `independence` contract in `pyproject.toml`.
2. Add a study-specific `layers` contract (`cli -> export -> ingest -> models -> config`).
3. Add `"decision_lab.studies.<slug>.models"` to `source_modules` (and its `ingest`/`export` to `forbidden_modules`) in the purity `forbidden` contract.

## 4. Define Versioned JSON Schema Contract
1. Add strict Pydantic v2 models (`ConfigDict(extra="forbid")`) under `src/decision_lab/schemas/<slug>.py` with `SCHEMA_VERSION = "1.0.0"`.
2. Register the `SchemaContract` in `src/decision_lab/schemas/export.py` and re-export from `src/decision_lab/schemas/__init__.py`.
3. Run `make export-schemas` to generate and commit `schemas/<slug-kebab>.v1.schema.json`.

## 5. Add Offline Standardized Tests (`tests/studies/<slug>/`)
1. Add deterministic unit tests for domain math, monotonicity, calibration, and edge cases (never hit live APIs).
2. Add `tests/studies/<slug>/test_export_schema.py` validating a deterministic synthetic export against BOTH the Pydantic model and committed `schemas/<slug-kebab>.v1.schema.json` using `Draft202012Validator` (never `pytest.skip()`).
3. Add CLI parsing/execution coverage in `tests/test_cli.py`.

## 6. Verify Everything
Run the single CI-parity command and confirm 0 errors:
```bash
make verify
```
