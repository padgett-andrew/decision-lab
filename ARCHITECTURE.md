# Decision Lab Architecture (`ARCHITECTURE.md`)

## Workspace Layer DAG
Enforced mechanically by `import-linter` (`pyproject.toml`) and `tests/test_architecture.py`:

```text
decision_lab.cli                  (Unified CLI: list, export-schemas, study subcommands)
  └── decision_lab.studies.*      (Self-contained, mutually independent domain studies)
        ├── cli                   (Orchestrates ingest -> pure models -> export)
        ├── export                (Assembles & Pydantic-validates static JSON bundles)
        ├── ingest                (External HTTP, DuckDB parquet queries, local artifacts)
        └── models                (100% PURE statistical estimation, physics, EWPA, math)
  └── decision_lab.schemas        (Pydantic v2 bundle contracts + JSON Schema exporter)
  └── decision_lab.core | config  (Domain-agnostic scoring/CI primitives & workspace paths)
```

## Key Structural Boundaries
- **Study independence:** `decision_lab.studies.nfl_fourth_down`, `decision_lab.studies.screening_thresholds`, and `decision_lab.studies.spia_annuities` cannot import one another. Shared logic belongs in `src/decision_lab/core/`.
- **Pure computation vs. I/O:** `src/decision_lab/core/` and all study `models`, `mortality`, `social_security`, `lifecycle`, `strategies`, `calibration`, `validation`, and `product_landscape` modules operate strictly on in-memory NumPy/pandas inputs. Network fetches (`urllib`), DuckDB `read_parquet($1)` queries, and versioned JSON+NPZ model artifact persistence (`models.json` + `models.npz`) live exclusively in `ingest/` (`src/decision_lab/studies/nfl_fourth_down/ingest/datasets.py`) or `export/`.
- **Parameterized I/O:** DuckDB queries pass parquet path lists as bound parameters (`read_parquet($1, union_by_name=true)`); HTTP fetches enforce `https://` scheme validation before opening sockets.

## Cross-Repo Schema Contracts (`decision-lab` -> `apadgett-com`)
Pydantic v2 strict models (`extra="forbid"`) in `src/decision_lab/schemas/` are the single source of truth for static JSON artifacts consumed by `apadgett-com`:

| Study | Schema Version | Committed JSON Schema | Consumer Bundle |
| :--- | :--- | :--- | :--- |
| `nfl_fourth_down` | `1.0.0` | `schemas/nfl-fourth-down.v1.schema.json` | `decision-lab-nfl.json` |
| `screening_thresholds` | `1.0.0` | `schemas/screening-thresholds.v1.schema.json` | `decision-lab-screening.json` |
| `spia_annuities` | `1.0.0` | `schemas/spia-annuities.v1.schema.json` | `decision-lab-spia.json` |

Regenerate schemas deterministically with `make export-schemas`. Drift between Pydantic models and `schemas/` fails `tests/test_architecture.py`.

## Standardized Test Layout
- `tests/test_architecture.py`: AST pure-model I/O checks, study directory symmetry, schema drift checks.
- `tests/test_cli.py`, `tests/test_core_evaluation.py`: root CLI & shared evaluation unit tests.
- `tests/studies/<slug>/`: per-study offline unit tests + non-skipping `test_export_schema.py` validating synthetic exports against Draft 2020-12 JSON Schemas.
