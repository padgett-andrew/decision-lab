# Decision Lab Architecture (`ARCHITECTURE.md`)

Hybrid **Rust / WebAssembly + Python 3.12** workspace:
- **Rust (`crates/` + `packages/decision-engine/`)** is the single source of truth for interactive study kernels (`nfl`, `screening`, `mortality`, `spia`) and retirement planning engines (`social_security`, `tax`, `monte_carlo`, `optimizer`), compiling once to native CLI binaries (static Study 03 JSON, Draft 2020-12 schemas, terminal demos) and feature-split multi-runtime WASM (`@apadgett/decision-engine/studies` and `@apadgett/decision-engine/planning` for Cloudflare Workers `workerd`, browser, and Node 24).
- **Python (`src/decision_lab/`)** owns empirical data-ingestion and statistical estimation pipelines (`nfl_fourth_down`, `screening_thresholds`) and domain-agnostic scoring utilities (`src/decision_lab/core/`).

## Rust Workspace Layout
```text
Cargo.toml (v2.0.0)
├── crates/decision-engine            (#![forbid(unsafe_code)], pure zero-I/O, WASM-safe core)
│   ├── src/types.rs, error.rs        (Unified v2.0 camelCase wire & domain contracts)
│   ├── src/mortality.rs              (SSA 2023 + SOA 2012 IAM single & couples J&S curves)
│   ├── src/nfl/                      (Study 01: air density, wind vectors, 11-pt GH kick, WP, EWPA)
│   ├── src/screening/                (Study 02: 32-pt GL Plackett copula, Pauker-Kassirer, sweeps)
│   ├── src/spia/                     (Study 03: SPIA pricing, CRRA/AEW, 3-bucket tax, couples, bundle)
│   ├── src/social_security/          (Planning: single & couples claiming, spousal/survivor, bridge)
│   ├── src/tax/                      (Planning: 50-state 2026 taxes, LTCG, NIIT, SS tax, RMD, IRMAA, Roth)
│   ├── src/monte_carlo/              (Planning: 1928–2025 block bootstrap, guardrails, 3-bucket sim)
│   └── src/optimizer/                (Planning: 5-objective joint SS x Roth x SPIA x 401(k) optimizer)
├── crates/decision-engine-wasm       (cdylib + rlib wasm-bindgen bindings; features: studies, planning)
├── crates/decision-engine-cli        (Native CLI: `spia-export [--summary]`, `export-schema`, `demo`)
└── packages/decision-engine          (`@apadgett/decision-engine` v2.0.0: `./studies`, `./planning`, `.`)
```

## Feature-Split WASM Subpaths (`v2.0.0`)
- **`@apadgett/decision-engine/studies`** (`--no-default-features --features studies`): lean ~233 KB raw / ~101 KB gzip WASM bundle containing ONLY Study 01 (`nfl`), Study 02 (`screening`), and Study 03 (`spia` + `mortality`) with zero `state_taxes_2026.json`, zero `serde_json`, and zero planning engines.
- **`@apadgett/decision-engine/planning`** (`--no-default-features --features planning`): full ~866 KB raw / ~322 KB gzip retirement planning engine (50-state 2026 tax schedules, Social Security Lab, Roth Ladder, 1928–2025 Historical Returns, Monte Carlo, Retire Age Solver, Joint Optimizer, Couples SPIA).
- **`@apadgett/decision-engine`** (root): re-exports both `studies` and `planning` APIs over a single unified `wasm-planning` instance.
- **Zero-drift TypeScript types:** `scripts/generate-ts-types.mjs` compiles Rust `schemars` `Contract::Deserialize` (inputs) and `Contract::Serialize` (outputs) catalogs into `packages/decision-engine/src/generated/`.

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
- **Pure Rust core:** `crates/decision-engine/src/` forbids `unsafe` and performs zero filesystem, network, environment, or wall-clock I/O (enforced by `crates/decision-engine/tests/mortality_parity.rs`).
- **Python study independence:** `decision_lab.studies.nfl_fourth_down` and `decision_lab.studies.screening_thresholds` cannot import one another. Shared Python math belongs in `src/decision_lab/core/`.
- **Pure Python computation vs. I/O:** `src/decision_lab/core/` and study `models` / `calibration` modules operate strictly on in-memory NumPy/pandas inputs; network fetches (`urllib`) and DuckDB `read_parquet($1)` queries live exclusively in `ingest/` or `export/`.

## Cross-Repo Schema Contracts (`decision-lab` -> `apadgett-com`)

| Study | Bundle Owner | Interactive Runtime | Schema Version | Committed JSON Schema | Consumer Bundle |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nfl_fourth_down` | Python (`pydantic`) | Rust/WASM (`/studies`) | `1.0.0` | `schemas/nfl-fourth-down.v1.schema.json` | `decision-lab-nfl.json` |
| `screening_thresholds` | Python (`pydantic`) | Rust/WASM (`/studies`) | `1.0.0` | `schemas/screening-thresholds.v1.schema.json` | `decision-lab-screening.json` |
| `spia_annuities` | Rust (`schemars` / CLI) | Rust/WASM (`/studies`) | `1.0.0` | `schemas/spia-annuities.v1.schema.json` | `decision-lab-spia.json` |

Regenerate all schemas deterministically with `make export-schemas`. Schema drift fails `tests/test_architecture.py` (Python studies) and `crates/decision-engine-cli/tests/cli_export.rs` (Rust `spia_annuities`).

## Standardized Test Layout
- `crates/decision-engine/tests/`: `mortality_parity.rs`, `nfl_parity.rs`, `screening_parity.rs`, `spia_parity.rs` (backed by compact offline fixture `crates/decision-engine/tests/fixtures/actuarial_regression.json`), `ss_parity.rs`, `state_taxes.rs`, `tax_roth_tests.rs`, `monte_carlo_tests.rs`, `optimizer_tests.rs`, `retire_age_optimizer.rs`.
- `crates/decision-engine-cli/tests/cli_export.rs`: end-to-end `spia-export` and byte-for-byte `schemas/spia-annuities.v1.schema.json` drift checks.
- `scripts/smoke-test-engine.mjs`: multi-runtime end-to-end verification across Node 24, Browser ESM `WebAssembly.Module`, and real Cloudflare Workers `workerd` (Miniflare) for both `./studies` and `./planning`.
- `tests/test_architecture.py`: Python AST pure-model I/O checks, study symmetry, schema drift & Draft 2020-12 checks.
- `tests/studies/<slug>/`: per-study offline Python unit tests + non-skipping `test_export_schema.py`.
