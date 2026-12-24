/**
 * Strongly-typed WebAssembly runtime container and runtime-verified boundary decoders.
 *
 * Eliminates blind `as T` casts: every WASM binding is declared explicitly on
 * `StudiesWasmBindings` / `PlanningWasmBindings`, and every return value is validated
 * at runtime via TypeScript assertion predicates (`asserts value is T`).
 */
export function createWasmRuntime(label) {
    let bindings = null;
    let pending = null;
    return {
        isReady() {
            return bindings !== null;
        },
        requireBindings() {
            if (!bindings) {
                throw new Error(`[@apadgett/decision-engine] ${label} WASM runtime is not initialized. Call await initDecisionEngine() first.`);
            }
            return bindings;
        },
        markReady(loaded) {
            bindings = loaded;
        },
        initOnce(loader) {
            if (bindings)
                return Promise.resolve();
            if (!pending) {
                pending = loader()
                    .then((loaded) => {
                    bindings = loaded;
                })
                    .catch((err) => {
                    pending = null;
                    throw err;
                });
            }
            return pending;
        },
    };
}
function isObjectRecord(value) {
    return typeof value === "object" && value !== null && !Array.isArray(value);
}
function assertRecordKeys(value, fnName, requiredKeys) {
    if (!isObjectRecord(value)) {
        throw new Error(`[@apadgett/decision-engine] ${fnName} returned non-object payload (${typeof value}).`);
    }
    for (const key of requiredKeys) {
        if (!(key in value)) {
            throw new Error(`[@apadgett/decision-engine] ${fnName} returned malformed payload: missing required key "${key}".`);
        }
    }
}
export function decodeRecord(value, fnName, requiredKeys) {
    assertRecordKeys(value, fnName, requiredKeys);
    return value;
}
export function decodeNullableRecord(value, fnName, requiredKeys) {
    if (value === null || value === undefined)
        return null;
    assertRecordKeys(value, fnName, requiredKeys);
    return value;
}
function assertTypedArray(value, fnName, itemKeys) {
    if (!Array.isArray(value)) {
        throw new Error(`[@apadgett/decision-engine] ${fnName} expected array payload, got ${typeof value}.`);
    }
    if (value.length > 0) {
        assertRecordKeys(value[0], `${fnName}[0]`, itemKeys);
    }
}
export function decodeArray(value, fnName, itemKeys) {
    assertTypedArray(value, fnName, itemKeys);
    return value;
}
export function decodeFiniteNumber(value, fnName) {
    if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new Error(`[@apadgett/decision-engine] ${fnName} returned non-finite number: ${String(value)}.`);
    }
    return value;
}
export function decodeFloat64Array(value, fnName) {
    if (value instanceof Float64Array)
        return value;
    if (Array.isArray(value))
        return Float64Array.from(value);
    throw new Error(`[@apadgett/decision-engine] ${fnName} expected Float64Array, got ${typeof value}.`);
}
