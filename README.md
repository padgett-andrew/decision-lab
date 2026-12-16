# Decision Lab

A reproducible Python workspace for quantitative **decision-making and policy analysis**—combining Bayesian inference, causal trade-offs, option-value thinking, and proper out-of-sample calibration across real-world case studies.

Interactive companions and write-ups live on [`apadgett.com/projects/decision-lab`](https://apadgett.com/projects/decision-lab).

---

## Philosophy

Good decision-making and public policy analysis share the same core discipline:

1. **Model the actual counterfactual, not a simplified proxy.** Evaluate the full choice set (including option value, timing, and hidden constraints) rather than isolated point estimates.
2. **Propagate uncertainty end-to-end.** Report credible intervals and posterior probabilities of beating a baseline, not false precision.
3. **Validate out of sample with proper scoring rules.** Every probabilistic model is walk-forward or temporally validated using Brier score and log loss against transparent baselines.
4. **Separate reusable primitives from domain studies.** Shared decision-theoretic and calibration tools live in `decision_lab.core`; self-contained domain studies live under `decision_lab.studies/<slug>/`.

---

## Studies

| Study | CLI Group | Domain | Highlights |
| :--- | :--- | :--- | :--- |
| **01 · Weather, Timeouts & NFL 4th Downs** (`studies/nfl_fourth_down`) | `decision-lab nfl` | Sequential Decisions & Physics | 11 seasons of `nflverse` PBP (2016–2026) enriched with hourly airport `ASOS/METAR` air density & stadium wind vectors, Empirical-Bayes Laplace hierarchical kicking model, and option-value 2nd-half timeout pricing. Exports a 58 KB static JSON bundle to `apadgett-com`. |

---

## Usage

```bash
make setup        # Sync uv environment (Python 3.12+)
make list         # List registered decision & policy studies
make check        # Run Ruff lint + 400/500-line size check + pytest suite

# Study 01: NFL 4th-Down & Kicking Decisions
make nfl-ingest   # Download & clean 2016–2026 nflverse play-by-play
make nfl-metar    # Fetch/cache hourly IEM ASOS/METAR weather & wind vectors
make nfl-fit      # Fit Hierarchical Bayesian kick, WP, and Option-Value Timeout models
make nfl-export   # Export static JSON bundle to ../apadgett-com/src/data/decision-lab-nfl.json
```

---

## Project Structure

```text
├── data/reference/
│   └── nfl/stadiums.json                 # Study 01 reference data (32 stadium azimuths & ASOS IDs)
├── scripts/
│   └── check_file_sizes.py               # Enforces 400-line target / 500-line ceiling on src/
├── src/decision_lab/
│   ├── cli.py                            # Unified `decision-lab` CLI (`list`, `nfl ...`, future studies)
│   ├── config.py                         # Shared repo paths & per-study data layout helpers
│   ├── core/
│   │   └── evaluation.py                 # Reusable posterior summaries, breakeven p*, Brier & log loss
│   └── studies/
│       ├── __init__.py                   # Study registry metadata
│       └── nfl_fourth_down/              # Study 01: Weather, Timeouts & NFL 4th Downs
│           ├── cli.py
│           ├── config.py
│           ├── ingest/                   # nflverse PBP + IEM ASOS/METAR wind/density physics
│           ├── models/                   # Empirical-Bayes Laplace kick, WP, option-value timeout, EWPA
│           └── export/                   # Compact CSP-safe JSON exporter for apadgett-com
└── tests/
    ├── test_cli.py                       # Root CLI & study registry tests
    ├── test_core_evaluation.py           # Core decision-theoretic & calibration unit tests
    └── studies/nfl_fourth_down/          # Study 01 physics, model, bundle, and export contract tests
```

---

## Adding a New Decision or Policy Study

1. Create `src/decision_lab/studies/<study_slug>/` with `config.py` (using `get_study_paths("<study_slug>")`), pure `models/`, `ingest/`, optional `export/`, and `cli.py` (`register_subcommands`).
2. Register a `StudySpec` entry in `src/decision_lab/studies/__init__.py` and wire `register_subcommands` in `src/decision_lab/cli.py`.
3. Reuse `decision_lab.core.evaluation` for posterior trade-off summaries, breakeven thresholds, and proper scoring rules.
4. Add fast, fixture-backed unit tests under `tests/studies/<study_slug>/` (never hit live external APIs in automated tests) and pass `make check`.
