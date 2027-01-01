# `@apadgett/decision-engine` (`v2.0.0`)

Pure Rust/WebAssembly quantitative decision engine built from [`padgett-andrew/decision-lab`](https://github.com/padgett-andrew/decision-lab) with zero runtime dependencies and auto-generated TypeScript contracts.

## Lean Subpaths

Choose the narrowest subpath for your application to keep WebAssembly bundle sizes minimal:

| Import Path | Included Modules | Optimized Size (`wasm-opt -Oz`) |
| :--- | :--- | :--- |
| `@apadgett/decision-engine/studies` | Study 01 (`nfl`), Study 02 (`screening`), Study 03 (`spia` + `mortality`) — zero `state_taxes_2026.json` | ~233 KB raw / ~101 KB gzip |
| `@apadgett/decision-engine/planning` | Couples SPIA, Social Security Lab, 50-state 2026 taxes, Roth Ladder, 1928–2025 Historical Returns, Monte Carlo, Retire Age Solver, Joint Optimizer | ~866 KB raw / ~322 KB gzip |
| `@apadgett/decision-engine` | Unified root re-exporting both `studies` and `planning` over a single `wasm-planning` instance | ~866 KB raw / ~322 KB gzip |

## Runtimes

Every subpath resolves automatically via conditional `exports` (`workerd` -> `node` -> `browser` -> `default`), plus explicit `/workerd`, `/node`, and `/browser` entrypoints:

- **Cloudflare Workers (`workerd`):** Static ES `.wasm` module import + `initSync({ module })` (zero `fs`, zero `fetch`, zero runtime compilation).
- **Node 22/24 & Vitest (`node`):** `readFile` + `initSync`.
- **Browser / Vite (`browser`):** Streaming `WebAssembly.instantiateStreaming` via `await initDecisionEngine()`.

## Usage

```ts
// Study 01-03 lean bundle (e.g. apadgett.com)
import {
  bivariateNormalJointProb,
  evaluateNflFourthDown,
  evaluateSpia,
  initDecisionEngine,
} from "@apadgett/decision-engine/studies";

await initDecisionEngine();
const pJoint = bivariateNormalJointProb(0.85, 0.9, 0.35);
```

```ts
// Retirement & Tax Planning bundle (e.g. finance.apadgett.com)
import {
  getHistoricalAnnualReturns,
  initDecisionEngine,
  listStateTaxSchedules,
  runMonteCarloRetirement,
} from "@apadgett/decision-engine/planning";

await initDecisionEngine();
const states = listStateTaxSchedules(); // 51 U.S. jurisdictions (2026)
const series = getHistoricalAnnualReturns(); // 98 years (1928-2025)
```
