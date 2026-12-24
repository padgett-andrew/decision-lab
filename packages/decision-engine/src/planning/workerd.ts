/**
 * Cloudflare Workers (`workerd`) entrypoint for `@apadgett/decision-engine/planning`.
 *
 * Uses static ES module `.wasm` import + `initSync({ module })` for zero runtime
 * `WebAssembly.compile` / `fetch` / `fs` overhead.
 */

import * as wasm from "../wasm-planning/decision_engine_wasm.js";
import wasmModule from "../wasm-planning/decision_engine_wasm_bg.wasm";
import { planningRuntime } from "./runtime.js";

export function initDecisionEngine(): Promise<void> {
  if (!planningRuntime.isReady()) {
    wasm.initSync({ module: wasmModule });
    planningRuntime.markReady(wasm);
  }
  return Promise.resolve();
}

export * from "./runtime.js";
