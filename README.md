# Decision Lab

A reproducible Python workspace for quantitative **decision-making and policy analysis**—combining Bayesian inference, causal trade-offs, option-value thinking, and proper out-of-sample calibration across real-world case studies.

Interactive companions and write-ups live on [`apadgett.com/projects/decision-lab`](https://apadgett.com/projects/decision-lab).

---

## Philosophy

Good decision-making and public policy analysis share the same core discipline:

1. **Model the actual counterfactual, not a simplified proxy.** Evaluate the full choice set (including option value, timing, and hidden constraints) rather than isolated point estimates.
2. **Propagate uncertainty end-to-end.** Report credible intervals and posterior probabilities of beating a baseline, not false precision.
3. **Validate out of sample with proper scoring rules.** Every probabilistic model is walk-forward or temporally validated using Brier score and log loss against transparent baselines.
4. **Enforce clean boundaries mechanically.** Shared primitives live in `decision_lab.core`, self-contained studies live under `decision_lab.studies/<slug>/` (`import-linter` enforced), and web bundle exports conform to versioned JSON Schemas in `schemas/`.

---

## Studies

| Study | CLI Group | Domain | Highlights |
| :--- | :--- | :--- | :--- |
| **01 · Weather, Timeouts & NFL 4th Downs** (`studies/nfl_fourth_down`) | `decision-lab nfl` | Sequential Decisions & Physics | 11 seasons of `nflverse` PBP (2016–2026) enriched with hourly airport `ASOS/METAR` air density & stadium wind vectors, Empirical-Bayes Laplace hierarchical kicking model, and option-value 2nd-half timeout pricing. |
| **02 · Why More Tests Is Bad, Actually** (`studies/screening_thresholds`) | `decision-lab screening` | Bayesian Screening & Asymmetric Costs | Exact base-rate illusions, asymmetric error-cost regimes, Plackett Gaussian-copula correlated two-stage testing, and proper calibration vs. accuracy/F1 thresholds across clinical, FinTech, and AI evals. |
| **03 · Why Almost Nobody Buys Annuities** (`studies/spia_annuities`) | `decision-lab spia` | Longevity Insurance & Public Finance | SSA 2023 & SOA 2012 IAM mortality curves, Money's Worth Ratio adverse-selection decomposition, Social Security 67→70 public SPIA bridge, CRRA lifecycle optimal partial annuitization, and Monte Carlo shortfall calibration. |

---

## Usage

```bash
make setup                  # Sync uv environment (Python 3.12+)
make list                   # List registered decision & policy studies
make verify                 # Full CI parity: Ruff check + format + mypy + import-linter + file sizes + pytest
make verify-fast            # Fast inner-loop verification
make export-schemas         # Regenerate schemas/*.v1.schema.json from Pydantic v2 models
make sync-apadgett-schemas  # Regenerate and copy schemas/*.v1.schema.json to ../apadgett-com/schemas/decision-lab/

# Study 01: NFL 4th-Down & Kicking Decisions
make nfl-ingest       # Download & clean 2016–2026 nflverse play-by-play
make nfl-metar        # Fetch/cache hourly IEM ASOS/METAR weather & wind vectors
make nfl-fit          # Fit Hierarchical Bayesian kick, WP, and Option-Value Timeout models
make nfl-export       # Export static JSON bundle to ./exports/decision-lab-nfl.json (override OUT_DIR=...)

# Study 02: Bayesian Screening & Decision Thresholds
make screening-export # Export static JSON bundle to ./exports/decision-lab-screening.json

# Study 03: SPIAs & The Annuity Puzzle
make spia-export      # Export static JSON bundle to ./exports/decision-lab-spia.json

# Sync schemas & bundles to a sibling apadgett-com checkout (override APADGETT_DIR=...)
make sync-apadgett
```

---

## Project Structure

```text
├── schemas/                              # Committed Draft 2020-12 JSON Schemas for apadgett-com
├── data/reference/nfl/stadiums.json      # Study 01 reference data (34 team entries incl. OAK/SD relocations)
├── docs/adr/                             # Architecture Decision Records
├── scripts/check_file_sizes.py           # Enforces 400-line target / 500-line ceiling on src/
├── src/decision_lab/
│   ├── cli.py                            # Unified CLI (`list`, `export-schemas`, `nfl`, `screening`, `spia`)
│   ├── config.py                         # Shared repo paths & per-study data layout helpers
│   ├── core/evaluation.py                # Reusable posterior summaries, breakeven p*, Brier & log loss
│   ├── schemas/                          # Strict Pydantic v2 web bundle contracts & schema exporter
│   └── studies/
│       ├── nfl_fourth_down/              # Study 01 (`cli`, `config`, `ingest`, pure `models`, `export`)
│       ├── screening_thresholds/         # Study 02 (`cli`, `models`, `calibration`, `presets`, `citations`, `export`)
│       └── spia_annuities/               # Study 03 (`cli`, `mortality`, `models`, `social_security`, `lifecycle`, `strategies`, `validation`, `presets`, `citations`, `export`)
└── tests/
    ├── test_architecture.py              # Pure-model I/O AST guard, study layout, schema drift checks
    ├── test_cli.py                       # Root CLI & study registry tests
    ├── test_core_evaluation.py           # Core decision-theoretic & calibration unit tests
    └── studies/
        ├── nfl_fourth_down/              # Study 01 physics, models, bundle & JSON Schema tests
        ├── screening_thresholds/         # Study 02 screening, calibration & JSON Schema tests
        └── spia_annuities/               # Study 03 mortality, SPIA pricing, lifecycle, MC validation & schema tests
```

See [`ARCHITECTURE.md`](./ARCHITECTURE.md) and [`.agents/skills/add-study/SKILL.md`](./.agents/skills/add-study/SKILL.md) for adding new studies.
