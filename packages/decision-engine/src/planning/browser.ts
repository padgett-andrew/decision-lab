/** Browser / Vite entrypoint for `@apadgett/decision-engine/planning`. */

import * as wasm from "../wasm-planning/decision_engine_wasm.js";
import { planningRuntime } from "./runtime.js";

export function initDecisionEngine(
  wasmInput?: URL | string | BufferSource | Response | WebAssembly.Module
): Promise<void> {
  return planningRuntime.initOnce(async () => {
    if (wasmInput instanceof WebAssembly.Module) {
      wasm.initSync({ module: wasmInput });
    } else if (wasmInput !== undefined) {
      await wasm.default(wasmInput);
    } else {
      await wasm.default();
    }
    return wasm;
  });
}

export * from "./runtime.js";
