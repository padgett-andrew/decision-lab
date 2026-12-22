# Decision Lab — Agent Engineering Standards (`AGENTS.md`)

Hybrid **Rust / WebAssembly + Python 3.12 (`uv`)** workspace for quantitative decision-making and policy analysis studies:
- **Rust (`crates/decision-engine*`, `packages/decision-engine`):** Single source of truth for interactive & quantitative retirement engines (`mortality`, `spia`, `social_security`, `tax`, `monte_carlo`, `optimizer`), exported as multi-runtime WASM (`@apadgett/decision-engine`) for `apadgett.com` and `personal-finance` and as static Study 03 (`spia_annuities`) JSON + Draft 2020-12 schema via `decision-engine-cli`.
- **Python (`src/decision_lab/`):** Reproducible statistical studies (`nfl_fourth_down`, `screening_thresholds`) exporting schema-validated static JSON bundles for `apadgett.com/projects/decision-lab`.

## Hard Invariants (Mechanically Enforced)
1. **Pure, WASM-safe Rust core:** `crates/decision-engine` enforces `#![forbid(unsafe_code)]`, performs zero filesystem/network/env/wall-clock I/O (`tests/mortality_parity.rs`), compiles cleanly to `wasm32-unknown-unknown`, and passes `cargo clippy --workspace --all-targets --all-features -- -D warnings` + `cargo fmt --all --check`. Never commit `.wasm` binaries to `main` (published solely via orphan git tags in `.github/workflows/release-engine.yml`).
2. **Zero cross-study Python imports:** Studies under `src/decision_lab/studies/` are strictly independent (`lint-imports`). Share domain-agnostic Python math in `src/decision_lab/core/`.
3. **Pure Python models & core:** `src/decision_lab/core/` and every Python study's `models` modules must NEVER import `ingest`, `export`, `duckdb`, `urllib`, `httpx`, `pyarrow`, or `pickle`, nor call `read_parquet()` / `open()` (`lint-imports` + `tests/test_architecture.py`).
4. **Versioned web bundle contracts (zero drift):** Every exported study bundle MUST declare `meta.schema_version: "1.0.0"` and match its committed Draft 2020-12 JSON Schema in `schemas/` (`tests/test_architecture.py` for Python studies; `crates/decision-engine-cli/tests/cli_export.rs` for Rust `spia_annuities`). Keep `crates/decision-engine/tests/fixtures/spia_golden.json` intact as the permanent offline regression fixture.
5. **Python quality & size ceilings:** Ruff (`E,F,I,W,UP,B,C90,PL,SIM,TID,S,ARG`, `max-complexity=12`, `max-branches=12`, `max-statements=50`, `max-args=6`), `ruff format --check`, strict `mypy`, and `<= 400`-line target / `500`-line hard ceiling across `src/` (`scripts/check_file_sizes.py`).
6. **Offline deterministic CI tests:** Never call live APIs (`nflverse`, IEM, etc.) or `pytest.skip()` on missing exports inside `tests/`. Validate synthetic fixture exports against `schemas/` offline.
7. **Out-of-sample rigor:** Validate probabilistic models temporally or out-of-sample with proper scoring rules (`brier_score`, `log_loss`) and propagate posterior uncertainty (`summarize_draws`, `expected_value_comparison`).

## Required Verification Command
Run one command matching CI before committing:
```bash
make verify
```
`make verify` runs both `make python-verify` (ruff, format-check, mypy, import-linter, check-sizes, pytest) and `make rust-verify` (`cargo fmt --all --check`, `cargo clippy`, `cargo test --workspace --all-features`, `cargo check -p decision-engine-wasm --target wasm32-unknown-unknown`).

For fast inner-loop feedback, use `make verify-fast`. After editing Python Pydantic models in `src/decision_lab/schemas/` or Rust `SpiaWebBundle` types in `crates/decision-engine/src/spia/bundle_types.rs`, regenerate committed schemas with `make export-schemas`.

## Architecture, ADRs & Skills
- **Layer & contract map:** `ARCHITECTURE.md`
- **Architecture decisions:** `docs/adr/0001-study-isolation-and-schema-contracts.md`
- **Adding a new Python study:** `.agents/skills/add-study/SKILL.md`
