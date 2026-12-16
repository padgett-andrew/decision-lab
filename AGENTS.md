# Repository Engineering Standards (`AGENTS.md`)

This repository powers **Decision Lab** (`padgett-andrew/decision-lab`) — a reproducible Python 3.12 (`uv`) workspace for quantitative decision-making and policy analysis studies, exporting compact static JSON bundles for `apadgett.com/projects/decision-lab`.

## 1. Modularity & File Size Limits
- **Target size:** Keep Python source files under `src/` at `<= 400` lines.
- **Hard ceiling:** Strict `500`-line hard limit enforced in CI via `uv run python scripts/check_file_sizes.py`. Split oversized modules into focused files rather than adding exceptions.
- **Multi-study boundaries:** Keep domain-agnostic decision/policy analysis helpers in `src/decision_lab/core/` and self-contained domain studies under `src/decision_lab/studies/<study_slug>/`. Studies may import from `decision_lab.core` and `decision_lab.config`, never across sibling studies.

## 2. Modeling & Testing Discipline
- **Pure computation vs. I/O:** Keep statistical estimation, simulation, and policy evaluation pure and unit-testable without network calls or on-disk raw caches.
- **Offline CI tests:** Never depend on live external APIs (`nflverse`, IEM, census, etc.) inside `pytest`. Use deterministic synthetic data or checked-in fixtures.
- **Out-of-sample rigor:** Validate probabilistic models temporally or out-of-sample using proper scoring rules (`decision_lab.core.evaluation.brier_score`, `log_loss`) and report posterior uncertainty (`summarize_draws`, `expected_value_comparison`).

## 3. Required Verification Before Completing Work
Run and pass all checks before committing (automated via `.github/workflows/ci.yml`):
1. `uv run ruff check src tests scripts`
2. `uv run python scripts/check_file_sizes.py`
3. `uv run pytest -v`

Or run all three via `make check`.
