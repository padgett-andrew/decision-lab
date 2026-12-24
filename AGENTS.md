# Decision Lab — Agent Engineering Standards (`AGENTS.md`)

Hybrid **Rust / WebAssembly + Python 3.12 (`uv`)** workspace for quantitative decision-making and policy analysis studies:
- **Rust (`crates/decision-engine*`, `packages/decision-engine`):** Single source of truth for interactive study kernels (`nfl`, `screening`, `mortality`, `spia`) and quantitative retirement planning engines (`social_security`, `tax`, `monte_carlo`, `optimizer`), exported as feature-split multi-runtime WASM (`@apadgett/decision-engine/studies` and `@apadgett/decision-engine/planning`) for `apadgett.com` and `personal-finance` and as static Study 03 (`spia_annuities`) JSON + Draft 2020-12 schema via `decision-engine-cli`.
- **Python (`src/decision_lab/`):** Reproducible statistical data-pipeline studies (`nfl_fourth_down`, `screening_thresholds`) exporting schema-validated static JSON bundles for `apadgett.com/projects/decision-lab`.

## Hard Invariants (Mechanically Enforced)
1. **Pure, WASM-safe Rust core:** `crates/decision-engine` enforces `#![forbid(unsafe_code)]`, performs zero filesystem/network/env/wall-clock I/O (`crates/decision-engine/tests/mortality_parity.rs`), compiles cleanly to `wasm32-unknown-unknown` under both lean `--features studies` (zero `state_taxes_2026.json` or `serde_json`) and full `--features planning`, and passes `cargo clippy --workspace --all-targets --all-features -- -D warnings` + `cargo fmt --all --check`. Never commit `.wasm` binaries to `main` (published solely via orphan git tags in `.github/workflows/release-engine.yml`).
2. **Zero-drift auto-generated TypeScript contracts:** Never hand-edit `packages/decision-engine/src/generated/`. Regenerate from Rust `schemars` catalogs with `node scripts/generate-ts-types.mjs` and verify zero drift via `node scripts/generate-ts-types.mjs --check` + `npm --prefix packages/decision-engine run typecheck`.
3. **Zero cross-study Python imports:** Studies under `src/decision_lab/studies/` are strictly independent (`lint-imports`). Share domain-agnostic Python math in `src/decision_lab/core/`.
4. **Pure Python models & core:** `src/decision_lab/core/` and every Python study's `models` modules must NEVER import `ingest`, `export`, `duckdb`, `urllib`, `httpx`, `pyarrow`, or `pickle`, nor call `read_parquet()` / `open()` (`lint-imports` + `tests/test_architecture.py`).
5. **Versioned web bundle contracts (zero drift):** Every exported study bundle MUST declare `meta.schema_version: "1.0.0"` and match its committed Draft 2020-12 JSON Schema in `schemas/` (`tests/test_architecture.py` for Python studies; `crates/decision-engine-cli/tests/cli_export.rs` for Rust `spia_annuities`). Keep `crates/decision-engine/tests/fixtures/actuarial_regression.json` intact as the compact offline regression fixture.
6. **Quality & size ceilings (`standards.json`):** Ruff (`E,F,I,W,UP,B,C90,PL,SIM,TID,S,ARG`), `ruff format --check`, strict `mypy`, `scripts/refresh_state_taxes.py --check`, Python `<= 400`-line target / `500`-line ceiling (`scripts/check_file_sizes.py`), and Rust `<= 600`-line target / `1000`-line ceiling (`standards.json`).
7. **Offline deterministic CI tests:** Never call live APIs (`nflverse`, IEM, etc.) or `pytest.skip()` on missing exports inside `tests/`. Validate synthetic fixture exports against `schemas/` offline.
8. **Out-of-sample rigor:** Validate probabilistic models temporally or out-of-sample with proper scoring rules (`brier_score`, `log_loss`) and propagate posterior uncertainty (`summarize_draws`, `expected_value_comparison`).

## Required Verification Command
Run one command matching CI before committing:
```bash
make verify
```
`make verify` runs `make python-verify` (ruff, format-check, mypy, import-linter, check-sizes, `refresh_state_taxes.py --check`, pytest), `make rust-verify` (`cargo fmt --all --check`, `cargo clippy` across all features + lean `studies`, `cargo test --workspace --all-features`, dual `wasm32-unknown-unknown` feature checks), and `make engine-verify` (`generate-ts-types.mjs --check`, strict `tsc --noEmit`).

For fast inner-loop feedback, use `make verify-fast`. After editing Rust wire structs or Python Pydantic models, regenerate committed TypeScript types (`make generate-ts-types`) or JSON Schemas (`make export-schemas`).

## Architecture, ADRs & Skills
- **Layer & contract map:** `ARCHITECTURE.md`
- **Architecture decisions:** `docs/adr/0001-study-isolation-and-schema-contracts.md`
- **Adding a new Python study:** `.agents/skills/add-study/SKILL.md`
