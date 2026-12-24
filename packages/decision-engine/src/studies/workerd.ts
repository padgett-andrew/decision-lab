/**
 * Cloudflare Workers (`workerd`) entrypoint for `@apadgett/decision-engine/studies` (lean WASM).
 *
 * Uses static ES module `.wasm` import + `initSync({ module })` for zero runtime
 * `WebAssembly.compile` / `fetch` / `fs` overhead.
 */

import * as wasm from "../wasm-studies/decision_engine_wasm.js";
import wasmModule from "../wasm-studies/decision_engine_wasm_bg.wasm";
import { studiesRuntime } from "./runtime.js";

export function initDecisionEngine(): Promise<void> {
  if (!studiesRuntime.isReady()) {
    wasm.initSync({ module: wasmModule });
    studiesRuntime.markReady(wasm);
  }
  return Promise.resolve();
}

export * from "./runtime.js";
