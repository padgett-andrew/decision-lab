# `@apadgett/decision-engine`

Multi-runtime Rust/WASM quantitative financial decision engine built from [`padgett-andrew/decision-lab`](https://github.com/padgett-andrew/decision-lab).

## Runtimes

The package root resolves automatically via conditional `exports` (`workerd` -> `node` -> `browser` -> `default`):

- **Cloudflare Workers (`workerd`):** Static `.wasm` module import + synchronous `initSync`. Ready immediately without dynamic compilation.
- **Node 22/24, Astro SSG & Vitest (`node`):** Synchronous `fs.readFileSync` + `initSync`. Ready immediately without `fetch`.
- **Browser (`browser`):** Streaming `WebAssembly.instantiateStreaming` via `await initDecisionEngine()`.

Explicit subpath entrypoints (`@apadgett/decision-engine/workerd`, `/node`, `/browser`) are also available.

## Usage

```ts
import { initDecisionEngine, survivalCurve } from "@apadgett/decision-engine";

await initDecisionEngine(); // no-op on workerd/node; streaming init in browser
const curve = survivalCurve(65, "unisex", "general_pop", 0.72);
```
