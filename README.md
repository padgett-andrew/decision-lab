# Decision Lab

**Unified Rust / WebAssembly (`@apadgett/decision-engine v2.0`) + Python 3.12 (`uv`) quantitative modeling engine and interactive case-study workspace** — combining Bayesian inference, actuarial mathematics, 50-state 2026 progressive tax modeling, option-value decision theory, and out-of-sample calibration.

> **Live interactive simulators (zero auth, local Rust/WASM execution):**
> - **Decision Lab Hub:** [apadgett.com/projects/decision-lab](https://apadgett.com/projects/decision-lab)
> - **Study 01 — NFL 4th Downs:** [apadgett.com/projects/decision-lab/nfl-fourth-down](https://apadgett.com/projects/decision-lab/nfl-fourth-down)
> - **Study 02 — Bayesian Screening & Correlated Tests:** [apadgett.com/projects/decision-lab/screening-thresholds](https://apadgett.com/projects/decision-lab/screening-thresholds)
> - **Study 03 — Should I Buy an Annuity? (SPIA):** [apadgett.com/projects/decision-lab/spia-annuities](https://apadgett.com/projects/decision-lab/spia-annuities)
> - **Study 04 — Retirement & 50-State Tax Strategy Lab:** [apadgett.com/projects/decision-lab/retirement-tax](https://apadgett.com/projects/decision-lab/retirement-tax)
> - **Full Household Finance App (Interactive Demo):** [finance-demo.apadgett.com](https://finance-demo.apadgett.com)

---

## System Architecture

All interactive quantitative kernels live once in pure `#![forbid(unsafe_code)]`, zero-I/O Rust (`crates/decision-engine`) and compile into two feature-split multi-runtime WebAssembly subpaths (`@apadgett/decision-engine/studies` and `@apadgett/decision-engine/planning`) for **Browser**, **Node**, and **Cloudflare Workers (`workerd`)** — backed by auto-generated TypeScript contracts (`schemars` -> `packages/decision-engine/src/generated/`) and reproducible **Python 3.12 (`uv`)** empirical data pipelines for historical play-by-play and clinical calibration studies.

```mermaid
flowchart LR
  subgraph py["Python 3.12 (uv) Empirical Pipelines"]
    nflPy["nfl_fourth_down<br/>nflverse PBP + ASOS/METAR"]
    scrPy["screening_thresholds<br/>Plackett Copula + Calibration"]
    schemas["Draft 2020-12 JSON Schemas<br/>schemas/*.v1.schema.json"]
    nflPy --> schemas
    scrPy --> schemas
  end

  subgraph rust["Pure Rust Core (#![forbid(unsafe_code)], Zero I/O)"]
    studiesCore["studies feature<br/>nfl · screening · mortality · spia"]
    planningCore["planning feature<br/>51-State 2026 Tax · Roth/IRMAA<br/>Couples SS · 1928-2025 MC · Optimizer"]
    cli["decision-engine-cli<br/>spia-export · export-schema · demo"]
    studiesCore --> planningCore
    planningCore --> cli
    cli --> schemas
  end

  subgraph pkg["@apadgett/decision-engine v2.0 (Dual WASM + Generated TS)"]
    wasmStudies["./studies<br/>233 KB raw · 100 KB gzip"]
    wasmPlanning["./planning<br/>866 KB raw · 320 KB gzip"]
    tsGen["Generated TS Contracts<br/>packages/decision-engine/src/generated/"]
    studiesCore --> wasmStudies
    planningCore --> wasmPlanning
    cli --> tsGen
  end

  subgraph live["Live Consumers"]
    siteStudies["apadgett.com Studies 01-03<br/>Browser WASM + Static SSG"]
    siteStudy04["apadgett.com Study 04<br/>Retirement & 50-State Tax Lab"]
    finance["finance-demo.apadgett.com<br/>Cloudflare Workers + Browser WASM"]
    wasmStudies --> siteStudies
    schemas --> siteStudies
    wasmPlanning --> siteStudy04
    wasmPlanning --> finance
  end
```

---

## Feature-Split WASM Footprint & Local Benchmarks

Measured directly on the published `engine-v2.0.0` release binaries (`wasm-opt -Oz`, single-threaded Node runtime, zero network round-trips):

### Binary Sizes (`@apadgett/decision-engine v2.0.0`)

| Subpath | Cargo Feature Set | Raw `.wasm` | Gzip (`-9`) | Included Kernels |
| :--- | :--- | :---: | :---: | :--- |
| **`@apadgett/decision-engine/studies`** | `studies` | **233 KB** (`238,012 B`) | **100 KB** (`102,385 B`) | Study 01 (`nfl`), Study 02 (`screening`), Study 03 (`spia` + `mortality`); zero `state_taxes_2026.json` or `serde_json` |
| **`@apadgett/decision-engine/planning`** | `planning` | **866 KB** (`886,634 B`) | **320 KB** (`327,778 B`) | Full retirement & tax engine: all 50 states + DC 2026 tax schedules, Couples J&S SPIA, Couples Social Security Lab, Roth Ladder + IRMAA, 1928–2025 Historical Returns, Monte Carlo + Guyton-Klinger, Retire Age Solver, 5-Objective Joint Optimizer |

### Measured Local WASM Solve Latency

| Operation | Subpath | Workload | Median Latency | p95 Latency |
| :--- | :--- | :--- | :---: | :---: |
| Cold WASM instantiation | `./studies` / `./planning` | Compile + instantiate module | **3.9 ms** / **5.1 ms** | — |
| `evaluateNflEwpaCurve` | `./studies` | 15 kick distances, 11-pt Gauss-Hermite Laplace posterior | **0.31 ms** | 0.96 ms |
| `buildScreeningPrevalenceCurve` | `./studies` | 60 log-spaced points, exact 32-pt Gauss-Legendre Plackett copula | **0.18 ms** | 0.75 ms |
| `evaluateSpia` | `./studies` | Full 3-bucket tax placement + CRRA/AEW optimum + 5 strategies | **15.5 ms** | 16.2 ms |
| 51-Jurisdiction 2026 Tax Sweep | `./planning` | All 50 U.S. states + DC progressive/flat brackets, SS & pension rules | **2.8 ms** | 4.5 ms |
| `evaluateRothConversionLab` | `./planning` | 36-year schedule + 5-bracket sweep (`0/12/22/24/32%`) + 2-yr IRMAA lookback | **0.48 ms** | 1.31 ms |
| `evaluateSocialSecurityLab` | `./planning` | Couples 4×4 claiming matrix (62–70) + survivor step-up + bridge cost | **2.7 ms** | 3.5 ms |
| `runMonteCarloRetirement` | `./planning` | 500 paths × 41 yrs, 1928–2025 3-yr block bootstrap + Guyton-Klinger + progressive tax | **22.0 ms** | 23.9 ms |
| `optimizeJointStrategy` | `./planning` | 200 paired-CRN paths optimizing SS × Roth × SPIA jointly | **741 ms** | 754 ms |

---

## Interactive Studies & Visual Previews

Every chart below is generated deterministically from real `@apadgett/decision-engine v2.0` outputs and schema-validated bundles.

### Study 01 · Weather, Timeouts & NFL 4th Downs
**Live Simulator:** [apadgett.com/projects/decision-lab/nfl-fourth-down](https://apadgett.com/projects/decision-lab/nfl-fourth-down) · **Engine:** Python pipeline (`decision-lab nfl`) + Rust/WASM (`./studies`)

Combines 11 seasons of `nflverse` play-by-play data (2016–2026) with hourly `ASOS/METAR` barometric air density and stadium-axis wind vectors, an Empirical-Bayes Laplace hierarchical kicking model integrated with 11-point Gauss-Hermite quadrature, and option-value second-half timeout pricing.

![Study 01: NFL 4th-Down Kick vs. Punt EWPA across kick distances in 30°F Lambeau wind vs. 70°F Dome](./docs/assets/study-01-nfl-fourth-down.svg)

### Study 02 · Why More Tests Is Bad, Actually
**Live Simulator:** [apadgett.com/projects/decision-lab/screening-thresholds](https://apadgett.com/projects/decision-lab/screening-thresholds) · **Engine:** Python pipeline (`decision-lab screening`) + Rust/WASM (`./studies`)

Models base-rate illusions, Pauker-Kassirer asymmetric error cost thresholds, and correlated two-stage confirmatory testing via exact 32-point Gauss-Legendre integration of Plackett's bivariate Gaussian copula identity (zero Monte Carlo noise) across medical screening, payment fraud, and AI monitoring presets.

![Study 02: Bayesian Positive Predictive Value and Optimal Screening Regimes under Plackett Gaussian Copula Correlation](./docs/assets/study-02-screening-copula.svg)

### Study 03 · Why Almost Nobody Buys Annuities (SPIA)
**Live Simulator:** [apadgett.com/projects/decision-lab/spia-annuities](https://apadgett.com/projects/decision-lab/spia-annuities) · **Engine:** Rust native CLI (`decision-engine-cli spia-export`) + Rust/WASM (`./studies`)

Calibrates SSA 2023 population and SOA 2012 IAM annuitant mortality tables to decompose the Annuity Puzzle across Money's Worth Ratio wedges, Social Security 67->70 public SPIA bridging, 3-bucket tax placement (Traditional, Taxable, Roth), uninsured LTC liquidity buffers, and CRRA/AEW lifecycle optimization.

![Study 03: The Annuity Puzzle Optimal Annuitized Share Waterfall Decomposition](./docs/assets/study-03-spia-annuities.svg)

### Study 04 · Retirement & 50-State Tax Strategy Lab
**Live Playground:** [apadgett.com/projects/decision-lab/retirement-tax](https://apadgett.com/projects/decision-lab/retirement-tax) · **Production App:** [finance-demo.apadgett.com](https://finance-demo.apadgett.com) · **Engine:** Rust/WASM (`./planning`)

Exposes the full quantitative retirement engine directly in the browser with zero backend round-trips: all 50 U.S. states + DC 2026 progressive/flat tax schedules (including retirement-income exclusions and Social Security taxation), multi-year Roth conversion ladders with 2-year Medicare IRMAA lookback cliff avoidance, 4×4 couples Social Security claiming matrices, and 1928–2025 circular block-bootstrap Monte Carlo wealth fans with Guyton-Klinger guardrails.

![Study 04: 1928-2025 Block-Bootstrap Monte Carlo Real Wealth Fan Chart and 2026 50-State Retirement Tax Spread](./docs/assets/study-04-retirement-engine.svg)

---

## Core Design Principles

1. **Single source of truth across native, browser, Node, and Cloudflare Workers.** All interactive mathematical kernels live once in `#![forbid(unsafe_code)]` Rust (`crates/decision-engine`) with zero filesystem, network, environment, or wall-clock I/O—eliminating duplicate TypeScript math in downstream web apps.
2. **Model the actual counterfactual, not a simplified proxy.** Every study evaluates the full choice set—including timeout option value, correlated test errors, 3-bucket after-tax placement, Medicare IRMAA cliffs, and survivor step-up rules.
3. **Validate out of sample with proper scoring rules.** Probabilistic models are validated temporally or out of sample with Brier score, log loss, and exact analytical actuarial identities (`< 1e-12` parity tests).
4. **Mechanically enforced contracts and zero drift.** CI enforces zero-I/O Rust core checks, Python `import-linter` study isolation, committed Draft 2020-12 JSON Schemas (`schemas/*.v1.schema.json`), auto-generated TypeScript wire contracts (`scripts/generate-ts-types.mjs --check`), 2026 state-tax data provenance (`scripts/refresh_state_taxes.py --check`), and multi-runtime Node/Browser/`workerd` smoke tests.

---

## Quick Start & Canonical Commands

```bash
# Full CI verification (Python lint/mypy/import-linter/pytest + Rust fmt/clippy/tests/dual WASM + TS codegen & tsc)
make verify

# Fast inner-loop verification
make verify-fast

# Offline terminal showcase across Studies 01-03 and the Planning engine
make demo

# List all registered studies (Python + Rust/WASM)
make list

# Export Study 03 static bundle with terminal preset summary table
make export-spia

# Regenerate committed Draft 2020-12 JSON Schemas and TypeScript wire contracts
make export-schemas
make generate-ts-types

# Build optimized dual WASM subpaths & run Node / Browser / Cloudflare workerd smoke tests
node scripts/build-engine-pkg.mjs
```

---

## Repository Layout

```text
├── Cargo.toml                           # Rust workspace (v2.0.0)
├── crates/
│   ├── decision-engine/                 # Pure #![forbid(unsafe_code)] zero-I/O core (features: studies, planning, bundle, schema)
│   ├── decision-engine-wasm/            # wasm-bindgen camelCase bindings (feature-split studies + planning targets)
│   └── decision-engine-cli/             # Native CLI (`spia-export --summary`, `export-schema`, `demo`)
├── packages/decision-engine/            # `@apadgett/decision-engine` v2.0.0 (`./studies`, `./planning`, `.`)
├── src/decision_lab/                    # Python 3.12 (`uv`) empirical pipelines (`nfl_fourth_down`, `screening_thresholds`)
├── schemas/                             # Committed Draft 2020-12 JSON Schemas (`*.v1.schema.json`)
├── docs/assets/                         # Deterministic static SVG study visuals generated from real engine outputs
├── scripts/                             # TS codegen, dual WASM build, workerd smoke tests, state-tax refresh, file-size guard
└── tests/                               # Offline deterministic Python unit, schema-contract, and AST architecture tests
```

See [`ARCHITECTURE.md`](./ARCHITECTURE.md), [`AGENTS.md`](./AGENTS.md), and [`packages/decision-engine/README.md`](./packages/decision-engine/README.md) for detailed layer boundaries and runtime contracts.
