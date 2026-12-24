/** Node.js entrypoint for `@apadgett/decision-engine/planning`. */

import { readFile } from "node:fs/promises";
import * as wasm from "../wasm-planning/decision_engine_wasm.js";
import { planningRuntime } from "./runtime.js";

export function initDecisionEngine(wasmPath?: URL | string): Promise<void> {
  return planningRuntime.initOnce(async () => {
    const target =
      wasmPath ?? new URL("../wasm-planning/decision_engine_wasm_bg.wasm", import.meta.url);
    const bytes = await readFile(target);
    wasm.initSync({ module: bytes });
    return wasm;
  });
}

export * from "./runtime.js";
