# ADR 0001: Mechanical Study Isolation, Pure Models, and Versioned Schema Contracts

- **Status:** Accepted
- **Date:** 2026-12-18

## Context
Decision Lab hosts multiple quantitative policy and decision studies (`nfl_fourth_down`, `screening_thresholds`, and future studies) that export compact static JSON artifacts consumed by `apadgett-com`. Previously:
1. Study independence and pure-vs-I/O separation were prose-only rules in `AGENTS.md`. Over time, DuckDB `read_parquet()` calls and pickle persistence drifted into `studies/nfl_fourth_down/models/{pipeline,wp_fitting,win_prob}.py`, and `models/kicking.py` imported atmospheric physics back from `ingest/metar.py`.
2. Exported JSON bundles lacked a versioned machine-readable contract; `apadgett-com` hand-mirrored TypeScript types, and `test_export_schema.py` called `pytest.skip()` in CI when real artifacts were absent.
3. Ruff enforced only `E, F, I, W, UP`, allowing 250-LOC, 23-parameter, high-complexity functions (`export_web_bundle`, `evaluate_fourth_down_decision`, `enrich_kicks_with_metar`) inside otherwise `<500`-LOC files.

## Decision
1. **Enforce architecture mechanically via `import-linter` + AST tests:**
   - Configure `[tool.importlinter]` in `pyproject.toml` with `independence` across `decision_lab.studies.*`, strict `layers` (`cli -> export -> ingest -> models -> core|config`), and `forbidden` contracts preventing `core` and study `models` from importing `ingest`, `export`, `duckdb`, `urllib`, `httpx`, `pyarrow`, or `pickle`.
   - Backstop import boundaries with `tests/test_architecture.py`, which parses ASTs to reject `read_parquet`/`to_parquet`/`open` calls in pure modules and enforces standardized `tests/studies/<slug>/` layout.
   - Keep pure atmospheric physics in `models/physics.py` and consolidate DuckDB/parquet/pickle persistence in `ingest/datasets.py`.
2. **Adopt Pydantic v2 + Draft 2020-12 JSON Schema contracts:**
   - Define strict (`extra="forbid"`) Pydantic v2 bundle models under `src/decision_lab/schemas/` with explicit `meta.schema_version`.
   - Commit versioned JSON Schema files under `schemas/` (`nfl-fourth-down.v1.schema.json`, `screening-thresholds.v1.schema.json`) generated via `make export-schemas` and guarded against drift in CI.
   - Validate deterministic synthetic exports against committed JSON Schemas offline in every study's `test_export_schema.py` (never `pytest.skip()`).
3. **Tighten Ruff + single `make verify` entrypoint:**
   - Enable `E, F, I, W, UP, B, C90, PL, SIM, TID, S, ARG` (`max-complexity=12`, `max-branches=12`, `max-statements=50`, `max-args=6`) and `ruff format --check`.
   - Unify local and CI checks behind `make verify` and reusable `padgett-andrew/workflows/.github/workflows/python-verify.yml@v2`.

## Consequences
- **Positive:** Pure statistical models can be unit-tested in milliseconds without DuckDB, parquet caches, or network mocks; `apadgett-com` can validate committed JSON bundles directly against `schemas/*.v1.schema.json`; adding a new study follows a verified template.
- **Trade-offs:** Adding a new study requires registering it in `[tool.importlinter]` independence contracts and adding a Pydantic schema + committed JSON Schema under `schemas/` (documented in `.agents/skills/add-study/SKILL.md`).
