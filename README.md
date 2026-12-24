# Decision Lab

A hybrid **Rust / WebAssembly + Python 3.12** workspace for quantitative **decision-making, policy analysis, and retirement planning**—combining Bayesian inference, actuarial mathematics, 50-state 2026 tax modeling, option-value thinking, and proper out-of-sample calibration.

- Interactive case studies live on [`apadgett.com/projects/decision-lab`](https://apadgett.com/projects/decision-lab) (consuming `@apadgett/decision-engine/studies`).
- Interactive retirement & tax planning tools live on [`finance.apadgett.com`](https://finance.apadgett.com) (consuming `@apadgett/decision-engine/planning`).

---

## Philosophy

1. **Single source of truth across native, browser, Node, and Cloudflare Workers.** All interactive mathematical kernels live once in pure `#![forbid(unsafe_code)]` Rust (`crates/decision-engine`) and compile to feature-split WASM subpaths (`@apadgett/decision-engine/studies` and `@apadgett/decision-engine/planning`) with auto-generated TypeScript contracts.
2. **Model the actual counterfactual, not a simplified proxy.** Evaluate the full choice set—including option value, timing, correlated errors, taxes, and liquidity constraints.
3. **Validate out of sample with proper scoring rules.** Every probabilistic model is walk-forward or out-of-sample validated using Brier score and log loss against transparent baselines.
4. **Enforce clean boundaries mechanically.** Zero-I/O Rust core checks, Python `import-linter` contracts, committed Draft 2020-12 JSON Schemas in `schemas/`, auto-generated TypeScript drift checks, and real Cloudflare `workerd` smoke tests all run in CI.

---

## Studies & Planning Engine

| Module | Engine | CLI / Subpath | Highlights |
| :--- | :--- | :--- | :--- |
| **01 · Weather, Timeouts & NFL 4th Downs** | Python pipeline + Rust/WASM | `decision-lab nfl` · `@apadgett/decision-engine/studies` | 11 seasons of `nflverse` PBP (2016–2026) enriched with hourly `ASOS/METAR` air density & stadium wind vectors, 11-pt Gauss-Hermite Laplace kicking posterior, and option-value 2nd-half timeout pricing. |
| **02 · Why More Tests Is Bad, Actually** | Python pipeline + Rust/WASM | `decision-lab screening` · `@apadgett/decision-engine/studies` | Exact base-rate illusions, Pauker-Kassirer asymmetric error thresholds, exact 32-pt Gauss-Legendre Plackett Gaussian-copula correlated two-stage testing, and calibration analysis. |
| **03 · Why Almost Nobody Buys Annuities** | Rust native + WASM | `decision-engine-cli spia-export` · `@apadgett/decision-engine/studies` | SSA 2023 & SOA 2012 IAM mortality curves, additive Money's Worth Ratio decomposition, Social Security 67→70 public SPIA bridge, 3-bucket tax location, and CRRA/AEW lifecycle optimization. |
| **Retirement & Tax Planning Engine** | Rust/WASM | `decision-engine-cli demo` · `@apadgett/decision-engine/planning` | All 51 U.S. jurisdictions' 2026 income tax rules, Couples J&S SPIA, Single/Couples Social Security Claiming Lab, Roth Conversion Ladder, canonical 1928–2025 real returns, Guyton-Klinger guardrails, Monte Carlo, Retire Age Solver, and 5-objective Joint Optimizer. |

---

## Quick Start

```bash
# Full CI verification (Python + Rust + dual WASM checks + Rust->TS drift + strict tsc)
make verify

# Fast inner-loop checks
make verify-fast

# Offline terminal showcase across Studies 01-03 and the Planning engine
make demo

# List all registered studies (Python + Rust/WASM)
make list

# Export Study 03 bundle with terminal preset summary table
make export-spia

# Regenerate Draft 2020-12 JSON Schemas and TypeScript wire contracts
make export-schemas
make generate-ts-types

# Build optimized dual WASM subpaths & run Node 24 / Browser / Cloudflare workerd smoke tests
node scripts/build-engine-pkg.mjs
```

---

## Repository Structure

```text
├── Cargo.toml                           # Rust workspace (v2.0.0)
├── crates/
│   ├── decision-engine/                 # Pure #![forbid(unsafe_code)] core (features: studies, planning, bundle, schema)
│   ├── decision-engine-wasm/            # wasm-bindgen camelCase bindings (studies + planning targets)
│   └── decision-engine-cli/             # Native CLI (`spia-export --summary`, `export-schema`, `demo`)
├── packages/decision-engine/            # `@apadgett/decision-engine` v2.0.0 (`./studies`, `./planning`, `.`)
├── src/decision_lab/                    # Python 3.12 statistical pipelines (`nfl_fourth_down`, `screening_thresholds`)
├── schemas/                             # Committed Draft 2020-12 JSON Schemas (`*.v1.schema.json`)
├── scripts/                             # Codegen (`generate-ts-types.mjs`), dual WASM build, workerd smoke tests, tax refresh
└── tests/                               # Offline Python unit, schema-contract, and AST architecture tests
```

See [`ARCHITECTURE.md`](./ARCHITECTURE.md), [`AGENTS.md`](./AGENTS.md), and [`packages/decision-engine/README.md`](./packages/decision-engine/README.md) for architecture details and runtime contracts.
