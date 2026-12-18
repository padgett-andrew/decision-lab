# Decision Lab — Agent Engineering Standards (`AGENTS.md`)

Reproducible Python 3.12 (`uv`) workspace for quantitative decision-making and policy analysis studies, exporting compact, schema-validated static JSON bundles for `apadgett.com/projects/decision-lab`.

## Hard Invariants (Mechanically Enforced)
1. **Zero cross-study imports:** Studies under `src/decision_lab/studies/` are strictly independent (`lint-imports`). Share domain-agnostic math in `src/decision_lab/core/`.
2. **Pure models & core:** `src/decision_lab/core/` and every study's `models` modules must NEVER import `ingest`, `export`, `duckdb`, `urllib`, `httpx`, `pyarrow`, or `pickle`, nor call `read_parquet()` / `open()` (`lint-imports` + `tests/test_architecture.py`).
3. **Versioned web bundle contracts:** Every exported study bundle MUST declare `meta.schema_version`, validate via Pydantic v2 models in `src/decision_lab/schemas/`, and match committed Draft 2020-12 JSON Schemas in `schemas/` (zero drift).
4. **Complexity & file-size ceilings:** Ruff (`E,F,I,W,UP,B,C90,PL,SIM,TID,S,ARG`, `max-complexity=12`, `max-branches=12`, `max-statements=50`, `max-args=6`), `ruff format --check`, and `<= 400`-line target / `500`-line hard ceiling across `src/` (`scripts/check_file_sizes.py`).
5. **Offline deterministic CI tests:** Never call live APIs (`nflverse`, IEM, etc.) or `pytest.skip()` on missing exports inside `tests/`. Validate synthetic fixture exports against `schemas/` offline.
6. **Out-of-sample rigor:** Validate probabilistic models temporally or out-of-sample with proper scoring rules (`brier_score`, `log_loss`) and propagate posterior uncertainty (`summarize_draws`, `expected_value_comparison`).

## Required Verification Command
Run one command matching CI before committing:
```bash
make verify
```
For fast inner-loop feedback while iterating, use `make verify-fast`. After editing Pydantic contract models in `src/decision_lab/schemas/`, regenerate schemas with `make export-schemas`.

## Architecture, ADRs & Skills
- **Layer & contract map:** `ARCHITECTURE.md`
- **Architecture decisions:** `docs/adr/0001-study-isolation-and-schema-contracts.md`
- **Adding a new study:** `.agents/skills/add-study/SKILL.md`
