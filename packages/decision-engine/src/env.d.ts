declare module "node:fs" {
  export function readFileSync(path: URL | string): Uint8Array;
}

declare module "*.wasm" {
  const wasmModule: WebAssembly.Module;
  export default wasmModule;
}
