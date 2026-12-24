/** Node.js entrypoint for `@apadgett/decision-engine/studies` (lean WASM). */

import { readFile } from "node:fs/promises";
import * as wasm from "../wasm-studies/decision_engine_wasm.js";
import { studiesRuntime } from "./runtime.js";

export function initDecisionEngine(wasmPath?: URL | string): Promise<void> {
  return studiesRuntime.initOnce(async () => {
    const target =
      wasmPath ?? new URL("../wasm-studies/decision_engine_wasm_bg.wasm", import.meta.url);
    const bytes = await readFile(target);
    wasm.initSync({ module: bytes });
    return wasm;
  });
}

export * from "./runtime.js";
