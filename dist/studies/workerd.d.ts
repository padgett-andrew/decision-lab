/**
 * Cloudflare Workers (`workerd`) entrypoint for `@apadgett/decision-engine/studies` (lean WASM).
 *
 * Uses static ES module `.wasm` import + `initSync({ module })` for zero runtime
 * `WebAssembly.compile` / `fetch` / `fs` overhead.
 */
export declare function initDecisionEngine(): Promise<void>;
export * from "./runtime.js";
