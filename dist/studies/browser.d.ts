/** Browser / Vite entrypoint for `@apadgett/decision-engine/studies` (lean WASM). */
export declare function initDecisionEngine(wasmInput?: URL | string | BufferSource | Response | WebAssembly.Module): Promise<void>;
export * from "./runtime.js";
