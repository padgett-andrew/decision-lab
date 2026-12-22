# Decision Lab Architecture (`ARCHITECTURE.md`)

Hybrid **Rust / WebAssembly + Python 3.12** workspace:
- **Rust (`crates/` + `packages/decision-engine/`)** is the single source of truth for interactive & quantitative retirement engines (`mortality`, `spia`, `social_security`, `tax`, `monte_carlo`, `optimizer`), compiling once to native CLI binaries (static Study 03 JSON + Draft 2020-12 schema) and multi-runtime WASM (`@apadgett/decision-engine` for Cloudflare Workers `workerd`, browser, and Node 24).
- **Python (`src/decision_lab/`)** owns statistical/empirical data-pipeline studies (`nfl_fourth_down`, `screening_thresholds`) and domain-agnostic scoring utilities (`src/decision_lab/core/`).

## Rust Workspace Layout
```text
Cargo.toml
├── crates/decision-engine        (#![forbid(unsafe_code)], pure zero-I/O, WASM-safe core)
│   ├── src/types.rs, error.rs    (Shared wire & domain contracts)
│   ├── src/mortality.rs          (SSA 2023 + SOA 2012 IAM single & couples J&S curves)
│   ├── src/spia/                 (SPIA pricing, CRRA/AEW, 3-bucket tax, couples, Study 03 bundle)
│   ├── src/social_security/      (Single & couples claiming, spousal/survivor step-up, bridge)
│   ├── src/tax/                  (Federal/state brackets, LTCG, NIIT, SS tax, RMD, IRMAA, Roth)
│   ├── src/monte_carlo/          (1928–2025 circular block bootstrap, guardrails, 3-bucket sim)
│   └── src/optimizer.rs          (Joint SS × Roth × SPIA optimizer)
├── crates/decision-engine-wasm   (cdylib + rlib wasm-bindgen bindings)
├── crates/decision-engine-cli    (Native CLI: `spia-export`, `export-schema`)
└── packages/decision-engine      (Multi-runtime `@apadgett/decision-engine` npm/git-tag wrapper)
```

## Python Workspace Layer DAG
Enforced mechanically by `import-linter` (`pyproject.toml`) and `tests/test_architecture.py`:

```text
decision_lab.cli                  (Unified Python CLI: list, export-schemas, nfl, screening)
  └── decision_lab.studies.*      (Self-contained, mutually independent Python studies)
        ├── cli                   (Orchestrates ingest -> pure models -> export)
        ├── export                (Assembles & Pydantic-validates static JSON bundles)
        ├── ingest                (External HTTP, DuckDB parquet queries, local artifacts)
        └── models                (100% PURE statistical estimation, physics, EWPA, math)
  └── decision_lab.schemas        (Pydantic v2 bundle contracts + JSON Schema exporter)
  └── decision_lab.core | config  (Domain-agnostic scoring/CI primitives & workspace paths)
```

## Key Structural Boundaries
- **Pure Rust core:** `crates/decision-engine/src/` forbids `unsafe` and performs zero filesystem, network, environment, or wall-clock I/O (mechanically enforced by `crates/decision-engine/tests/mortality_parity.rs`).
- **Python study independence:** `decision_lab.studies.nfl_fourth_down` and `decision_lab.studies.screening_thresholds` cannot import one another. Shared Python math belongs in `src/decision_lab/core/`.
- **Pure Python computation vs. I/O:** `src/decision_lab/core/` and study `models` / `calibration` modules operate strictly on in-memory NumPy/pandas inputs; network fetches (`urllib`) and DuckDB `read_parquet($1)` queries live exclusively in `ingest/` or `export/`.

## Cross-Repo Schema Contracts (`decision-lab` -> `apadgett-com`)

| Study | Engine Owner | Schema Version | Committed JSON Schema | Consumer Bundle |
| :--- | :--- | :--- | :--- | :--- |
| `nfl_fourth_down` | Python (`pydantic`) | `1.0.0` | `schemas/nfl-fourth-down.v1.schema.json` | `decision-lab-nfl.json` |
| `screening_thresholds` | Python (`pydantic`) | `1.0.0` | `schemas/screening-thresholds.v1.schema.json` | `decision-lab-screening.json` |
| `spia_annuities` | Rust (`schemars` / CLI) | `1.0.0` | `schemas/spia-annuities.v1.schema.json` | `decision-lab-spia.json` |

Regenerate all schemas deterministically with `make export-schemas`. Schema drift fails `tests/test_architecture.py` (Python studies) and `crates/decision-engine-cli/tests/cli_export.rs` (Rust `spia_annuities`).

## Standardized Test Layout
- `crates/decision-engine/tests/`: `mortality_parity.rs`, `spia_parity.rs` (locked against permanent offline fixture `tests/fixtures/spia_golden.json`), `ss_parity.rs`, `tax_roth_tests.rs`, `monte_carlo_tests.rs`.
- `crates/decision-engine-cli/tests/cli_export.rs`: end-to-end `spia-export` and byte-for-byte `schemas/spia-annuities.v1.schema.json` drift checks.
- `tests/test_architecture.py`: Python AST pure-model I/O checks, study symmetry, schema drift & Draft 2020-12 checks.
- `tests/studies/<slug>/`: per-study offline Python unit tests + non-skipping `test_export_schema.py`.
